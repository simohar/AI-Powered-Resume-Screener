import pathlib
import unittest

from resume_screener.core import ResumeScreener, make_text_file


FIXTURES_DIR = pathlib.Path(__file__).parent / "fixtures"


class ResumeScreenerUnitTests(unittest.TestCase):
    def setUp(self):
        self.screener = ResumeScreener()

    def test_preprocess_preserves_technical_terms(self):
        processed = self.screener.preprocess_text(
            "Built APIs in C++, C#, Node.js and improved CI/CD automation for AI tools."
        )
        self.assertIn("cpp", processed)
        self.assertIn("csharp", processed)
        self.assertIn("nodejs", processed)
        self.assertIn("cicd", processed)
        self.assertIn("ai", processed)

    def test_extract_experience_returns_highest_detected_value(self):
        text = "Software engineer with 2 years of experience in Python and 5+ years experience in support."
        self.assertEqual(self.screener.extract_experience(text), 5)

    def test_duplicate_resume_is_skipped(self):
        first_resume = make_text_file("Python developer with APIs and Git.", "alex_resume.txt")
        second_resume = make_text_file("Python developer with APIs and Git.", "alex_resume_copy.txt")

        result = self.screener.add_resumes([first_resume, second_resume], ["Alex", "Alex Copy"])

        self.assertEqual(result.added_count, 1)
        self.assertEqual(result.duplicate_count, 1)
        self.assertEqual(len(self.screener.resumes_df), 1)

    def test_similarity_populates_explanations(self):
        self.screener.set_job_description(
            "Python developer needed with Git, APIs, technical writing, open source, and community experience."
        )

        resume = make_text_file(
            (
                "Python developer with 3 years of experience. "
                "Wrote API documentation, contributed to open source, and supported community workshops."
            ),
            "sam.txt",
        )
        self.screener.add_resumes([resume], ["Sam"])

        candidate = self.screener.get_candidate_report(0)
        self.assertIsNotNone(candidate)
        self.assertGreater(candidate["similarity_score"], 0)
        self.assertIn("python", candidate["common_skills"])
        self.assertIn("technical writing", candidate["common_skills"])
        self.assertIn("git", candidate["missing_skills"])


class ResumeScreenerIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.screener = ResumeScreener()

    def load_fixture(self, filename: str, display_name: str):
        content = (FIXTURES_DIR / filename).read_text(encoding="utf-8")
        return make_text_file(content, display_name)

    def test_end_to_end_ranking_filter_and_export(self):
        jd_text = (FIXTURES_DIR / "job_description.txt").read_text(encoding="utf-8")
        self.screener.set_job_description(jd_text)

        resumes = [
            self.load_fixture("candidate_strong.txt", "strong_candidate.txt"),
            self.load_fixture("candidate_partial.txt", "partial_candidate.txt"),
            self.load_fixture("candidate_irrelevant.txt", "irrelevant_candidate.txt"),
        ]
        result = self.screener.add_resumes(resumes, ["Taylor", "Jordan", "Morgan"])

        self.assertEqual(result.added_count, 3)
        self.assertEqual(len(self.screener.resumes_df), 3)
        self.assertEqual(self.screener.resumes_df.iloc[0]["name"], "Taylor")
        self.assertGreater(
            self.screener.resumes_df.iloc[0]["similarity_score"],
            self.screener.resumes_df.iloc[-1]["similarity_score"],
        )

        filtered = self.screener.filtered_candidates(top_n=2, min_score=0.05, name_query="")
        self.assertLessEqual(len(filtered), 2)
        self.assertTrue((filtered["similarity_score"] >= 0.05).all())

        export_df = self.screener.export_dataframe(filtered)
        self.assertIn("match_percent", export_df.columns)
        self.assertIn("diagnostics", export_df.columns)
        self.assertTrue(export_df["name"].iloc[0] in {"Taylor", "Jordan"})


if __name__ == "__main__":
    unittest.main()
