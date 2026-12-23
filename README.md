# AdaptLearn — Curriculum-Aware Personalized Learning Assistant (RAG)

An AI-powered learning platform that organizes student study materials (PDF, DOCX, TXT, MD) by **Subject → Unit → Topic**, answers doubts using **Hybrid Retrieval-Augmented Generation (RAG)**, generates **topic-wise MCQs & flip flashcards**, and tracks **weak topics (<70% mastery)** on an interactive analytics dashboard.

## Key Features
- **Multi-Format Syllabus Ingestion:** Upload PDF, DOCX, TXT, or Markdown notes; automatically detects Units and Topics and indexes overlapping chunks.
- **Hybrid RAG Retriever:** Combines sublinear TF-IDF (lexical precision for technical terms) with TruncatedSVD latent semantic vectors for curriculum-filtered search.
- **3-Mode AI Engine (Zero-Failure Failover):**
  1. **Google Gemini API** (`gemini-2.5-flash`) via `.env` or the top-bar **AI Mode** settings modal.
  2. **Local Ollama** (`llama3.2` on `http://127.0.0.1:11434`).
  3. **Offline Grounded RAG Fallback** (works 100% offline with zero API key).
- **3 Explanation Styles:** Simple, Exam-Ready, and Deep Dive answers with verifiable `[Source]` citations.
- **Practice Arena & Analytics:** Auto-generated MCQs with instant grading/explanations, interactive flip flashcards with mastery tracking, Chart.js progress graphs, and automated weak-topic study recommendations.

## Quick Start (Windows 11)
1. Double-click **`run_windows.bat`** (or run `py -m venv .venv`, `.\.venv\Scripts\Activate.ps1`, `pip install -r requirements.txt`, `python -m backend.app`).
2. Open **`http://127.0.0.1:5000`** in your browser.
3. *(Optional)* To enable live Gemini responses, copy `.env.example` to `.env` and add your free key from [Google AI Studio](https://aistudio.google.com/apikey), or click **AI Mode** in the top navbar.