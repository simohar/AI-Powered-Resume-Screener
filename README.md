# AI-Powered Resume Screener

This project is a Streamlit-based resume screening application designed to help recruiters, students, and hiring teams quickly compare multiple resumes against a target job description. The app processes PDF, DOCX, and TXT resumes, extracts useful candidate information, and ranks applicants using a TF-IDF and cosine similarity approach. It is built as a practical MVP that demonstrates how natural language processing can support early-stage candidate screening while still keeping the system transparent and easy to understand.

## Features

- Upload multiple resumes in PDF, DOCX, or TXT format
- Load a job description from `jobdescription.txt` or paste one manually
- Clean and preprocess text while preserving technical terms such as `C++`, `C#`, and `Node.js`
- Extract candidate skills, years of experience, and key qualification sentences
- Score resumes against the job description using TF-IDF vectorization and cosine similarity
- Rank candidates by match score and display diagnostic insights
- Filter results by top candidates, minimum score, and candidate name
- Export the current ranked results to CSV

## Tech Stack

The project is built with Python and Streamlit for the user interface. Data handling is powered by pandas, while scikit-learn provides TF-IDF vectorization and similarity scoring. NLTK supports text preprocessing, tokenization, and stopword handling. Resume parsing uses PyPDF2 for PDFs and python-docx for Word documents. Plotly is used to generate interactive charts for match analysis and skill summaries.

## How to Run

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run resume_screener_app.py
```

Once the app starts, open the local Streamlit URL in your browser. Load or paste the job description, apply it, upload resumes, and review the ranking table, charts, and candidate detail view.

To run the included tests:

```bash
python3 -m unittest discover -s tests -v
```

## Project Structure

The project separates the user interface from the core screening logic. `resume_screener_app.py` contains the Streamlit frontend, including upload controls, filters, charts, and export actions. The `resume_screener/` package contains the reusable screening engine for parsing resumes, preprocessing text, extracting structured signals, computing similarity scores, and generating reports. This makes the MVP easier to maintain and extend.

## Current Limitations and Future Improvements

The current version uses TF-IDF keyword-based matching, which is fast and interpretable but not fully semantic. It does not include a backend API, database, authentication layer, or advanced recommendation engine. Future improvements could include embedding-based matching, stronger entity extraction, better candidate classification, recruiter feedback loops, and a production-ready backend architecture.
