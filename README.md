# College Help Assistant

A Retrieval-Augmented Generation (RAG) assistant for college documents built with **LangChain**, **LangGraph**, the **Google Gemini API**, **Chroma**, and **Streamlit**.

## Project Structure

```text
college Assistant/
├── app.py                              # Streamlit chat UI (history, sources, error handling)
├── config.py                           # Loads .env settings and defaults
├── ingest.py                           # PDF loader, chunker, Gemini embeddings, Chroma upsert
├── rag.py                              # LangGraph flow (route -> retrieve -> grade -> answer/rewrite/decline)
├── evaluate.py                         # Evaluation runner and failure reporter
├── test_retrieval.py                   # Terminal Q&A and offline LangGraph self-test
├── prompts/                            # Versioned prompt templates (v1)
│   ├── router_v1.txt
│   ├── relevance_v1.txt
│   ├── rewrite_v1.txt
│   ├── answer_v1.txt
│   ├── decline_v1.txt
│   └── eval_judge_v1.txt
├── data/                               # Put college PDFs here (includes sample_college_handbook.pdf)
├── tests/
│   └── test_offline.py                 # Offline unit and Streamlit UI tests (no API key required)
├── .github/workflows/ci.yml            # GitHub Actions CI workflow (runs offline tests)
├── Dockerfile                          # Container image for the Streamlit app
├── .dockerignore
├── .env.example                        # Environment variable template
├── .gitignore                          # Excludes .env, chroma_db/, .venv/, __pycache__/
└── requirements.txt
```

## Architecture

1. **Ingestion (`ingest.py`)**: Reads PDFs from `data/`, extracts non-empty pages with `file_name` and 1-based `page` metadata, splits them with `RecursiveCharacterTextSplitter`, embeds with `gemini-embedding-001`, and stores chunks in Chroma (`chroma_db/`) using deterministic SHA-256 IDs so re-runs do not create duplicates.
2. **LangGraph Retrieval Flow (`rag.py`)**:
   - `route_question`: Classifies whether the query belongs to college documents (`retrieve`) or should be declined (`decline`).
   - `retrieve`: Queries Chroma for the top matching chunks.
   - `check_relevance`: Grades retrieved chunks as `relevant` or `irrelevant`.
   - `rewrite_query`: Rewrites the search query and retries `retrieve` **once** if results are irrelevant.
   - `generate_answer` / `decline`: Answers strictly from retrieved excerpts with file name and page number citations, or declines when the answer is not in the documents.
3. **Versioned Prompts (`prompts/`)**: `router_v1.txt`, `relevance_v1.txt`, `rewrite_v1.txt`, `answer_v1.txt`, `decline_v1.txt`, and `eval_judge_v1.txt` (configured via `PROMPT_VERSION`).
4. **Streamlit Chat App (`app.py`)**: Interactive chat UI that maintains session history, displays deduplicated file/page sources, and maps Gemini, Chroma, and configuration errors into clear UI messages.

---

## How to Run Step-by-Step (Windows PowerShell)

### Step 1: Open the project folder

```powershell
cd "c:\Users\Tast\Desktop\college Assistant"
```

### Step 2: Create a virtual environment and install packages

*(Skip if `.venv` is already set up.)*

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

On macOS/Linux, use `python3 -m venv .venv` and `./.venv/bin/python` instead of `.\.venv\Scripts\python.exe`.

### Step 3: Create `.env` and add your Gemini API key

```powershell
Copy-Item .env.example .env
```

Open `.env` and set your Google AI Studio API key:

```env
GOOGLE_API_KEY=your_actual_gemini_api_key
GEMINI_MODEL=gemini-3.8-flash
GEMINI_EMBEDDING_MODEL=gemini-embedding-001
PROMPT_VERSION=v1
```

### Step 4: Add PDFs to `data/`

Place your college PDF files inside `data/`. A sample 5-page PDF ([sample_college_handbook.pdf](data/sample_college_handbook.pdf)) is already included so you can test immediately.

### Step 5: Ingest PDFs into Chroma

```powershell
.\.venv\Scripts\python.exe ingest.py
```

- Splits PDFs into chunks, generates Gemini embeddings, and persists them in `chroma_db/`.
- Prints the number of PDF files, pages, parsed chunks, newly added chunks, and total chunks in Chroma.
- Safe to run multiple times—existing chunk IDs are skipped with zero duplicates.

### Step 6: Test the LangGraph retrieval flow in the terminal

Ask a single question:

```powershell
.\.venv\Scripts\python.exe test_retrieval.py "When is the add/drop deadline?"
```

Or launch an interactive terminal Q&A loop (type `exit` or `quit` to stop):

```powershell
.\.venv\Scripts\python.exe test_retrieval.py
```

### Step 7: Launch the Streamlit chat app

```powershell
.\.venv\Scripts\streamlit.exe run app.py
```

Open the local URL printed in the terminal (default: `http://localhost:8501`).
- Use **Clear chat history** in the sidebar to reset the conversation.
- Use **Reload knowledge base** in the sidebar after re-running `ingest.py`.

### Step 8: Run evaluation (optional)

Once you have an `eval_questions.json` file with test questions, expected answers, and expected file/page numbers:

```powershell
.\.venv\Scripts\python.exe evaluate.py
```

---

## Run with Docker

1. Make sure `.env` exists and `data/` contains your PDFs.
2. Build the image:
   ```powershell
   docker build -t college-assistant .
   ```
3. Ingest PDFs into a mounted `chroma_db/` volume (if not already ingested):
   ```powershell
   docker run --rm --env-file .env `
     -v "${PWD}\data:/app/data" `
     -v "${PWD}\chroma_db:/app/chroma_db" `
     college-assistant python ingest.py
   ```
4. Start the Streamlit web app:
   ```powershell
   docker run --rm --env-file .env -p 8501:8501 `
     -v "${PWD}\data:/app/data" `
     -v "${PWD}\chroma_db:/app/chroma_db" `
     college-assistant
   ```

---

## Testing & Evaluation

### Offline CI Tests (No API Key Required)

```powershell
.\.venv\Scripts\python.exe test_retrieval.py --self-test
.\.venv\Scripts\python.exe evaluate.py --self-test
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

### Evaluation Result

- **Live evaluation (`evaluate.py`)**: **Not yet run.** `eval_questions.json` has not been created yet and live evaluation against Gemini/Chroma has not been executed. Once `ingest.py` has been run with your `.env` key and `eval_questions.json` is ready, run:
  ```powershell
  .\.venv\Scripts\python.exe evaluate.py
  ```
- **Offline verification results**:
  - `test_retrieval.py --self-test`: Passed all 4 LangGraph paths (`retrieve -> relevant -> answer`, `irrelevant -> rewrite -> retry -> answer`, `irrelevant -> rewrite -> retry -> irrelevant -> decline`, and `route -> decline`).
  - `evaluate.py --self-test`: Passed offline scoring & failure-reporting check (`2/4 (50.0%)` on synthetic dataset intentionally containing 1 citation mismatch and 1 unanswerable hallucination).
  - `unittest discover -s tests -v`: Passed offline prompt, chunk ID determinism, error formatting, and Streamlit `AppTest` checks.
