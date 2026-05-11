# AI Study Guide Generator

Upload your course PDFs and generate summaries, key concepts, flashcards, and quizzes using AI.

## Features

- **Q&A** — Ask questions about your documents, get answers with source citations
- **Summary** — Generate a clear 5–8 sentence summary
- **Key Concepts** — Extract and define the most important terms
- **Flashcards** — Create 5 question/answer pairs for revision
- **Quiz** — Generate 5 multiple-choice questions with scoring

## Setup

```bash
pip install -r requirements.txt
```

Create a `.env` file with your Groq API key:

```
GROQ_API_KEY=your_key_here
```

## Usage

```bash
streamlit run app.py
```

Upload a PDF, then explore the tabs.
