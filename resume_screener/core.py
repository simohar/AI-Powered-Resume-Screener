"""Business logic for resume parsing, scoring, and reporting."""

from __future__ import annotations

import hashlib
import io
import re
from dataclasses import dataclass, field
from typing import Any

import docx
import nltk
import pandas as pd
from PyPDF2 import PdfReader
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .config import (
    EXPERIENCE_PATTERNS,
    IMPORTANT_WORDS,
    QUALIFICATION_KEYWORDS,
    SKILL_PATTERNS,
    SPECIAL_TERM_REPLACEMENTS,
)


def ensure_nltk_data() -> None:
    """Download required NLTK assets on first use."""
    for resource, path in (
        ("punkt", "tokenizers/punkt"),
        ("stopwords", "corpora/stopwords"),
    ):
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(resource, quiet=True)


@dataclass
class Message:
    level: str
    text: str


@dataclass
class BatchResult:
    added_count: int = 0
    duplicate_count: int = 0
    skipped_count: int = 0
    messages: list[Message] = field(default_factory=list)


class ResumeScreener:
    """Core service used by the Streamlit application and tests."""

    def __init__(self) -> None:
        ensure_nltk_data()
        self.vectorizer = TfidfVectorizer(
            max_features=2000,
            stop_words="english",
            ngram_range=(1, 2),
            token_pattern=r"(?u)\b[a-zA-Z0-9_]{2,}\b",
        )
        self.job_description = ""
        self.processed_job_description = ""
        self.job_vector = None
        self.job_skills: list[str] = []
        self.resumes_df = pd.DataFrame()
        self.is_fitted = False

    def preprocess_text(self, text: str) -> str:
        """Normalize text for matching while preserving technical skills."""
        if not text or not isinstance(text, str):
            return ""

        normalized = text.lower()
        for pattern, replacement in SPECIAL_TERM_REPLACEMENTS:
            normalized = pattern.sub(replacement, normalized)

        normalized = re.sub(r"[^a-z0-9_\s+-]", " ", normalized)
        normalized = re.sub(r"\s+", " ", normalized).strip()

        tokens = word_tokenize(normalized)
        stop_words = set(stopwords.words("english")) - IMPORTANT_WORDS
        filtered_tokens = [token for token in tokens if token not in stop_words and len(token) > 1]
        return " ".join(filtered_tokens)

    def _supported_file_type(self, file_obj: Any) -> str | None:
        file_type = getattr(file_obj, "type", "")
        file_name = getattr(file_obj, "name", "")
        extension = file_name.rsplit(".", 1)[-1].lower() if "." in file_name else ""
        if file_type == "application/pdf" or extension == "pdf":
            return "pdf"
        if (
            file_type == "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
            or extension == "docx"
        ):
            return "docx"
        if file_type == "text/plain" or extension == "txt":
            return "txt"
        return None

    def extract_text_from_pdf(self, file_obj: Any) -> str:
        file_obj.seek(0)
        pdf_reader = PdfReader(file_obj)
        text_parts: list[str] = []
        for page in pdf_reader.pages:
            page_text = page.extract_text()
            if page_text:
                text_parts.append(page_text.strip())
        return " ".join(text_parts).strip()

    def extract_text_from_docx(self, file_obj: Any) -> str:
        file_obj.seek(0)
        document = docx.Document(file_obj)
        paragraphs = [paragraph.text.strip() for paragraph in document.paragraphs if paragraph.text.strip()]
        return "\n".join(paragraphs).strip()

    def extract_text_from_txt(self, file_obj: Any) -> str:
        file_obj.seek(0)
        raw = file_obj.read()
        if isinstance(raw, bytes):
            return raw.decode("utf-8", errors="ignore").strip()
        return str(raw).strip()

    def extract_text(self, file_obj: Any) -> tuple[str, str | None]:
        """Return extracted text and an optional error message."""
        file_kind = self._supported_file_type(file_obj)
        if not file_kind:
            return "", f"Unsupported file format for {getattr(file_obj, 'name', 'file')}."

        try:
            if file_kind == "pdf":
                return self.extract_text_from_pdf(file_obj), None
            if file_kind == "docx":
                return self.extract_text_from_docx(file_obj), None
            return self.extract_text_from_txt(file_obj), None
        except Exception as exc:  # pragma: no cover - specific parser errors vary by platform
            file_name = getattr(file_obj, "name", "file")
            return "", f"Could not read {file_name}: {exc}"

    def _normalize_for_hash(self, text: str) -> str:
        return re.sub(r"\s+", " ", text.lower()).strip()

    def _content_hash(self, text: str) -> str:
        return hashlib.sha1(self._normalize_for_hash(text).encode("utf-8")).hexdigest()

    def _existing_hashes(self) -> set[str]:
        if self.resumes_df.empty or "content_hash" not in self.resumes_df.columns:
            return set()
        return set(self.resumes_df["content_hash"].dropna().tolist())

    def extract_skills(self, text: str) -> list[str]:
        lowered = text.lower()
        found_skills: list[str] = []
        for skill, patterns in SKILL_PATTERNS.items():
            if any(re.search(pattern, lowered) for pattern in patterns):
                found_skills.append(skill)
        return found_skills

    def extract_experience(self, text: str) -> int:
        max_experience = 0
        lowered = text.lower()
        for pattern in EXPERIENCE_PATTERNS:
            matches = pattern.findall(lowered)
            for match in matches:
                if isinstance(match, tuple):
                    for item in match:
                        if item.isdigit():
                            max_experience = max(max_experience, int(item))
                elif str(match).isdigit():
                    max_experience = max(max_experience, int(match))
        return max_experience

    def extract_key_qualifications(self, text: str) -> list[str]:
        sentences = re.split(r"(?<=[.!?])\s+|\n+", text)
        qualifications: list[str] = []
        seen: set[str] = set()
        for sentence in sentences:
            cleaned = re.sub(r"\s+", " ", sentence).strip(" -•\t")
            normalized = cleaned.lower()
            if len(cleaned) < 20 or normalized in seen:
                continue
            if any(keyword in normalized for keyword in QUALIFICATION_KEYWORDS):
                qualifications.append(cleaned)
                seen.add(normalized)
            if len(qualifications) == 5:
                break
        return qualifications

    def _build_candidate_record(self, name: str, file_obj: Any) -> tuple[dict[str, Any] | None, list[Message]]:
        messages: list[Message] = []
        extracted_text, error = self.extract_text(file_obj)
        filename = getattr(file_obj, "name", name)

        if error:
            messages.append(Message("warning", error))
            return None, messages

        if not extracted_text.strip():
            messages.append(Message("warning", f"No text extracted from {filename}."))
            return None, messages

        processed_text = self.preprocess_text(extracted_text)
        if not processed_text:
            messages.append(Message("warning", f"Insufficient usable text in {filename}."))
            return {
                "name": name,
                "filename": filename,
                "original_text": extracted_text,
                "processed_text": "",
                "skills": [],
                "experience": 0,
                "key_qualifications": [],
                "common_skills": [],
                "missing_skills": self.job_skills.copy(),
                "similarity_score": 0.0,
                "status": "insufficient_data",
                "diagnostics": ["Insufficient text after preprocessing."],
                "content_hash": self._content_hash(extracted_text),
            }, messages

        content_hash = self._content_hash(extracted_text)
        if content_hash in self._existing_hashes():
            messages.append(Message("info", f"Skipped duplicate resume: {filename}."))
            return None, messages

        skills = self.extract_skills(extracted_text)
        experience = self.extract_experience(extracted_text)
        qualifications = self.extract_key_qualifications(extracted_text)

        return {
            "name": name,
            "filename": filename,
            "original_text": extracted_text,
            "processed_text": processed_text,
            "skills": skills,
            "experience": experience,
            "key_qualifications": qualifications,
            "common_skills": [],
            "missing_skills": [],
            "similarity_score": 0.0,
            "status": "ready",
            "diagnostics": [],
            "content_hash": content_hash,
        }, messages

    def set_job_description(self, job_description: str) -> list[Message]:
        if not job_description or not isinstance(job_description, str):
            raise ValueError("Invalid job description.")

        processed_jd = self.preprocess_text(job_description)
        if not processed_jd:
            raise ValueError("Job description is empty after preprocessing.")

        self.job_description = job_description
        self.processed_job_description = processed_jd
        self.job_skills = self.extract_skills(job_description)
        self.vectorizer = TfidfVectorizer(
            max_features=2000,
            stop_words="english",
            ngram_range=(1, 2),
            token_pattern=r"(?u)\b[a-zA-Z0-9_]{2,}\b",
        )
        self.job_vector = self.vectorizer.fit_transform([processed_jd])
        self.is_fitted = True

        messages = [Message("success", f"Job description loaded with {len(self.job_skills)} detected skills.")]
        if not self.resumes_df.empty:
            self.calculate_similarity()
            messages.append(Message("info", "Similarity scores refreshed with the updated job description."))
        return messages

    def add_resumes(self, resume_files: list[Any], candidate_names: list[str] | None = None) -> BatchResult:
        result = BatchResult()
        existing_hashes = self._existing_hashes()
        new_records: list[dict[str, Any]] = []

        for index, file_obj in enumerate(resume_files):
            name = (
                candidate_names[index]
                if candidate_names and index < len(candidate_names) and candidate_names[index].strip()
                else f"Candidate_{index + 1}"
            )
            record, messages = self._build_candidate_record(name.strip(), file_obj)
            result.messages.extend(messages)

            if record is None:
                last_message = messages[-1].text.lower() if messages else ""
                if "duplicate" in last_message:
                    result.duplicate_count += 1
                else:
                    result.skipped_count += 1
                continue

            if record["content_hash"] in existing_hashes:
                result.duplicate_count += 1
                result.messages.append(Message("info", f"Skipped duplicate resume: {record['filename']}."))
                continue

            existing_hashes.add(record["content_hash"])
            new_records.append(record)

        if new_records:
            new_df = pd.DataFrame(new_records)
            self.resumes_df = pd.concat([self.resumes_df, new_df], ignore_index=True)
            result.added_count = len(new_records)
            if self.job_vector is not None and self.is_fitted:
                self.calculate_similarity()

        return result

    def _diagnostics_for_candidate(
        self,
        processed_text: str,
        extracted_text: str,
        similarity_score: float,
        common_skills: list[str],
    ) -> tuple[str, list[str]]:
        diagnostics: list[str] = []
        status = "ready"
        if not extracted_text.strip():
            return "insufficient_data", ["No text extracted from file."]
        if not processed_text.strip():
            return "insufficient_data", ["Insufficient text after preprocessing."]
        if similarity_score == 0:
            diagnostics.append("No lexical overlap with the current job description.")
        if not common_skills and self.job_skills:
            diagnostics.append("No required skills matched the current job description.")
        if not diagnostics:
            diagnostics.append("Candidate parsed and scored successfully.")
        return status, diagnostics

    def calculate_similarity(self) -> None:
        if self.resumes_df.empty or self.job_vector is None or not self.is_fitted:
            return

        ready_mask = self.resumes_df["processed_text"].fillna("").str.strip().ne("")
        ready_texts = self.resumes_df.loc[ready_mask, "processed_text"].tolist()
        scores = [0.0] * len(self.resumes_df)

        if ready_texts:
            resume_vectors = self.vectorizer.transform(ready_texts)
            similarities = cosine_similarity(self.job_vector, resume_vectors)[0]
            similarity_index = 0
            for row_index, is_ready in enumerate(ready_mask.tolist()):
                if is_ready:
                    scores[row_index] = float(similarities[similarity_index])
                    similarity_index += 1

        self.resumes_df["similarity_score"] = scores
        self.resumes_df["common_skills"] = self.resumes_df["skills"].apply(
            lambda skills: sorted(set(skills).intersection(self.job_skills))
        )
        self.resumes_df["missing_skills"] = self.resumes_df["skills"].apply(
            lambda skills: sorted(set(self.job_skills).difference(skills))
        )

        diagnostics: list[list[str]] = []
        statuses: list[str] = []
        for _, row in self.resumes_df.iterrows():
            status, messages = self._diagnostics_for_candidate(
                row.get("processed_text", ""),
                row.get("original_text", ""),
                float(row.get("similarity_score", 0.0)),
                row.get("common_skills", []),
            )
            statuses.append(status if row.get("status") != "insufficient_data" else row.get("status"))
            diagnostics.append(messages if row.get("status") != "insufficient_data" else row.get("diagnostics", messages))

        self.resumes_df["status"] = statuses
        self.resumes_df["diagnostics"] = diagnostics
        self.resumes_df = self.resumes_df.sort_values(
            by=["similarity_score", "experience"],
            ascending=[False, False],
            kind="stable",
        ).reset_index(drop=True)

    def get_candidate_report(self, candidate_index: int) -> dict[str, Any] | None:
        if self.resumes_df.empty or candidate_index >= len(self.resumes_df):
            return None

        candidate = self.resumes_df.iloc[candidate_index]
        return {
            "name": candidate["name"],
            "filename": candidate["filename"],
            "similarity_score": float(candidate["similarity_score"]),
            "skills": candidate["skills"],
            "experience": int(candidate["experience"]),
            "key_qualifications": candidate["key_qualifications"],
            "common_skills": candidate["common_skills"],
            "missing_skills": candidate["missing_skills"],
            "status": candidate["status"],
            "diagnostics": candidate["diagnostics"],
        }

    def filtered_candidates(
        self,
        top_n: int | None = None,
        min_score: float = 0.0,
        name_query: str = "",
    ) -> pd.DataFrame:
        if self.resumes_df.empty:
            return pd.DataFrame()

        filtered = self.resumes_df.copy()
        filtered = filtered[filtered["similarity_score"] >= min_score]
        if name_query.strip():
            filtered = filtered[filtered["name"].str.contains(name_query.strip(), case=False, na=False)]
        if top_n is not None:
            filtered = filtered.head(top_n)
        return filtered.reset_index(drop=True)

    def export_dataframe(self, dataframe: pd.DataFrame | None = None) -> pd.DataFrame:
        export_df = self.resumes_df.copy() if dataframe is None else dataframe.copy()
        if export_df.empty:
            return export_df

        export_df["match_percent"] = (export_df["similarity_score"] * 100).round(2)
        for column in ("skills", "common_skills", "missing_skills", "key_qualifications", "diagnostics"):
            export_df[column] = export_df[column].apply(
                lambda values: " | ".join(values) if isinstance(values, list) else values
            )
        return export_df[
            [
                "name",
                "filename",
                "status",
                "match_percent",
                "experience",
                "skills",
                "common_skills",
                "missing_skills",
                "key_qualifications",
                "diagnostics",
            ]
        ].rename(columns={"experience": "experience_years"})

    def summary_report(self, dataframe: pd.DataFrame | None = None) -> str:
        report_df = self.resumes_df if dataframe is None else dataframe
        if report_df.empty:
            return "No candidates available for reporting."

        top_candidate = report_df.iloc[0]
        average_score = (report_df["similarity_score"].mean() * 100) if "similarity_score" in report_df else 0.0
        sufficient_count = int((report_df["status"] != "insufficient_data").sum())
        return (
            f"Candidates screened: {len(report_df)}\n"
            f"Candidates with sufficient data: {sufficient_count}\n"
            f"Average match score: {average_score:.2f}%\n"
            f"Top candidate: {top_candidate['name']} ({top_candidate['similarity_score'] * 100:.2f}%)\n"
            f"Top candidate matched skills: {', '.join(top_candidate['common_skills']) or 'None'}"
        )


def make_text_file(content: str, name: str = "resume.txt") -> io.BytesIO:
    """Small helper used in tests."""
    file_obj = io.BytesIO(content.encode("utf-8"))
    file_obj.name = name
    file_obj.type = "text/plain"
    return file_obj
