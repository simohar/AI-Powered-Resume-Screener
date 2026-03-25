import pandas as pd
import plotly.express as px
import streamlit as st

from resume_screener import ResumeScreener


def show_messages(messages):
    for message in messages:
        if message.level == "success":
            st.success(message.text)
        elif message.level == "warning":
            st.warning(message.text)
        else:
            st.info(message.text)


def format_results_dataframe(dataframe: pd.DataFrame) -> pd.DataFrame:
    if dataframe.empty:
        return dataframe

    display_df = dataframe.copy()
    display_df["Match (%)"] = (display_df["similarity_score"] * 100).round(2)
    display_df["Skills"] = display_df["skills"].apply(lambda values: ", ".join(values[:8]) if values else "None")
    display_df["Common Skills"] = display_df["common_skills"].apply(
        lambda values: ", ".join(values[:6]) if values else "None"
    )
    display_df["Missing Skills"] = display_df["missing_skills"].apply(
        lambda values: ", ".join(values[:6]) if values else "None"
    )
    display_df["Diagnostics"] = display_df["diagnostics"].apply(
        lambda values: " | ".join(values) if values else "None"
    )
    return display_df[
        [
            "name",
            "status",
            "Match (%)",
            "experience",
            "Skills",
            "Common Skills",
            "Missing Skills",
            "Diagnostics",
        ]
    ].rename(columns={"name": "Name", "status": "Status", "experience": "Experience (Years)"})


def load_job_description_from_file() -> str:
    with open("jobdescription.txt", "r", encoding="utf-8") as job_file:
        return job_file.read()


def main():
    st.set_page_config(
        page_title="AI-Powered Resume Screener",
        page_icon="📄",
        layout="wide",
    )

    st.title("📄 AI-Powered Resume Screener")
    st.markdown(
        "Screen resumes from PDF, DOCX, and TXT files, then rank candidates against a job description."
    )

    if "screener" not in st.session_state:
        st.session_state.screener = ResumeScreener()
    if "jd_text" not in st.session_state:
        st.session_state.jd_text = ""

    screener = st.session_state.screener

    with st.sidebar:
        st.header("Job Description")
        col_load, col_apply = st.columns(2)

        if col_load.button("Load file", use_container_width=True):
            try:
                st.session_state.jd_text = load_job_description_from_file()
                st.success("Loaded jobdescription.txt.")
            except FileNotFoundError:
                st.error("jobdescription.txt not found in the project folder.")
            except Exception as exc:
                st.error(f"Could not read jobdescription.txt: {exc}")

        st.session_state.jd_text = st.text_area(
            "Edit or paste the job description",
            value=st.session_state.jd_text,
            height=280,
            placeholder="Paste the target job description here or load jobdescription.txt.",
        )

        if col_apply.button("Apply JD", type="primary", use_container_width=True):
            try:
                messages = screener.set_job_description(st.session_state.jd_text)
                show_messages(messages)
            except ValueError as exc:
                st.error(str(exc))

        with st.expander("Job description status", expanded=False):
            st.write(f"Loaded: {'Yes' if screener.is_fitted else 'No'}")
            st.write(f"Detected skills: {', '.join(screener.job_skills) if screener.job_skills else 'None'}")
            if screener.processed_job_description:
                st.caption(f"Processed length: {len(screener.processed_job_description)} characters")

    left_col, right_col = st.columns([1.05, 1.35])

    with left_col:
        st.header("Upload Resumes")
        uploaded_files = st.file_uploader(
            "Choose resume files",
            type=["pdf", "docx", "txt"],
            accept_multiple_files=True,
            help="Upload multiple CVs in one batch.",
        )

        candidate_names = []
        if uploaded_files:
            st.caption("Review candidate names before processing.")
            for index, uploaded_file in enumerate(uploaded_files):
                default_name = uploaded_file.name.rsplit(".", 1)[0]
                candidate_names.append(
                    st.text_input(
                        f"Candidate {index + 1} name",
                        value=default_name,
                        key=f"candidate_name_{index}",
                    )
                )

            if st.button("Process Resumes", type="primary", use_container_width=True):
                with st.spinner("Parsing files and updating rankings..."):
                    result = screener.add_resumes(uploaded_files, candidate_names)
                if result.added_count:
                    st.success(f"Processed {result.added_count} resume(s).")
                if result.duplicate_count:
                    st.info(f"Skipped {result.duplicate_count} duplicate resume(s).")
                if result.skipped_count:
                    st.warning(f"Skipped {result.skipped_count} unreadable or unsupported resume(s).")
                show_messages(result.messages)

        st.header("Current Dataset")
        if screener.resumes_df.empty:
            st.info("Upload resumes to begin screening.")
        else:
            total_candidates = len(screener.resumes_df)
            sufficient_candidates = int((screener.resumes_df["status"] != "insufficient_data").sum())
            average_score = screener.resumes_df["similarity_score"].mean() * 100
            metric_col1, metric_col2, metric_col3 = st.columns(3)
            metric_col1.metric("Candidates", total_candidates)
            metric_col2.metric("Usable", sufficient_candidates)
            metric_col3.metric("Avg Match", f"{average_score:.2f}%")

            with st.expander("Synthetic report", expanded=True):
                st.code(screener.summary_report(), language="text")

    with right_col:
        st.header("Screening Results")
        if screener.resumes_df.empty:
            st.info("Results will appear here after processing resumes.")
        else:
            filter_col1, filter_col2, filter_col3 = st.columns(3)
            top_n = filter_col1.slider("Top N", min_value=1, max_value=len(screener.resumes_df), value=min(10, len(screener.resumes_df)))
            min_score = filter_col2.slider("Minimum match (%)", min_value=0, max_value=100, value=0)
            name_query = filter_col3.text_input("Search candidate", value="")

            filtered_df = screener.filtered_candidates(
                top_n=top_n,
                min_score=min_score / 100,
                name_query=name_query,
            )

            if filtered_df.empty:
                st.warning("No candidates match the current filters.")
            else:
                if not screener.is_fitted:
                    st.warning("Apply a job description to compute relevance scores.")
                elif (filtered_df["similarity_score"] == 0).all():
                    st.warning(
                        "All visible candidates scored 0%. This usually means parsing failed or the resumes share few terms with the job description."
                    )

                st.subheader("Ranking Table")
                st.dataframe(format_results_dataframe(filtered_df), use_container_width=True, hide_index=True)

                chart_df = filtered_df.copy()
                chart_df["match_percent"] = (chart_df["similarity_score"] * 100).round(2)

                st.subheader("Match Analysis")
                match_chart = px.bar(
                    chart_df,
                    x="name",
                    y="match_percent",
                    color="match_percent",
                    color_continuous_scale="blues",
                    labels={"name": "Candidate", "match_percent": "Match (%)"},
                    title="Candidate Match Ranking",
                )
                match_chart.update_layout(xaxis_tickangle=-35)
                st.plotly_chart(match_chart, use_container_width=True)

                skill_counts = {}
                for skill_list in filtered_df["skills"]:
                    for skill in skill_list:
                        skill_counts[skill] = skill_counts.get(skill, 0) + 1
                if skill_counts:
                    skills_df = (
                        pd.DataFrame(skill_counts.items(), columns=["Skill", "Count"])
                        .sort_values("Count", ascending=False)
                        .head(10)
                    )
                    st.subheader("Most Frequent Skills")
                    skills_chart = px.bar(
                        skills_df,
                        x="Count",
                        y="Skill",
                        orientation="h",
                        title="Top detected skills in the filtered candidate pool",
                    )
                    st.plotly_chart(skills_chart, use_container_width=True)

                st.subheader("Detailed Candidate View")
                selected_position = st.selectbox(
                    "Choose a candidate",
                    options=list(range(len(filtered_df))),
                    format_func=lambda idx: (
                        f"{filtered_df.iloc[idx]['name']} "
                        f"({filtered_df.iloc[idx]['similarity_score'] * 100:.2f}%)"
                    ),
                )
                selected_candidate = filtered_df.iloc[selected_position]

                detail_col1, detail_col2 = st.columns(2)
                detail_col1.write(f"**Name:** {selected_candidate['name']}")
                detail_col1.write(f"**Status:** {selected_candidate['status']}")
                detail_col1.write(f"**Match:** {selected_candidate['similarity_score'] * 100:.2f}%")
                detail_col2.write(f"**File:** {selected_candidate['filename']}")
                detail_col2.write(f"**Experience:** {selected_candidate['experience']} years")
                detail_col2.write(
                    f"**Matched skills:** {', '.join(selected_candidate['common_skills']) or 'None'}"
                )

                st.write("**Detected skills:**")
                st.write(", ".join(selected_candidate["skills"]) if selected_candidate["skills"] else "None")
                st.write("**Missing job-description skills:**")
                st.write(
                    ", ".join(selected_candidate["missing_skills"])
                    if selected_candidate["missing_skills"]
                    else "None"
                )
                st.write("**Diagnostics:**")
                for diagnostic in selected_candidate["diagnostics"]:
                    st.write(f"- {diagnostic}")
                st.write("**Key qualifications:**")
                if selected_candidate["key_qualifications"]:
                    for qualification in selected_candidate["key_qualifications"]:
                        st.write(f"- {qualification}")
                else:
                    st.write("No qualification sentences extracted.")

                export_df = screener.export_dataframe(filtered_df)
                st.download_button(
                    label="Download current results (CSV)",
                    data=export_df.to_csv(index=False),
                    file_name="resume_ranking_results.csv",
                    mime="text/csv",
                    use_container_width=True,
                )


if __name__ == "__main__":
    main()
