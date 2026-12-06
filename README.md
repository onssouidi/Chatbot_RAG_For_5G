# 5G Specifications Assistant

## Run on Windows

1. Open PowerShell in this project folder.
2. Run `.\Start-Chatbot.ps1`.
3. Open <http://127.0.0.1:8765/> in your browser.
4. Ask a question and expand its citation to inspect the source.
5. Press Ctrl+C in PowerShell to stop the demo.

The SQLite search index is included in `artifacts/`. Large local assets in
`work/` (the Qwen model, llama.cpp runtime, embedding weights, and bundled
Python dependencies) are excluded from Git and must be available locally to run
the demo. Place the llama.cpp runtime in `work/llama/` and the model files in
`work/models/`. The demo does not require an API key.

On another Windows x64 machine, install Python 3.12 and run:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r .\requirements.txt
.\Start-Chatbot.ps1 -PythonExe .\.venv\Scripts\python.exe
```

## Project layout

- `src/` - ingestion, search, answer generation, demo server, and evaluation code.
- `web/` - browser interface.
- `data/corpus/` - official TS 23.501 V18.12.0 and TS 24.501 V18.14.0 sources.
- `data/evaluation_questions.json` - labeled evaluation questions.
- `artifacts/` - generated chunks, SQLite index, and evaluation results.
- `scripts/` - PowerShell launchers for the demo and standalone model server.
- `work/` - local model files, llama.cpp runtime, and bundled Python dependencies.
- `docs/project-assignment.pdf` - assignment reference.

Keep `data/`, `artifacts/`, and `work/` alongside the project when copying it.
The launcher expects the local runtime, source documents, and search index there.

## Rebuild the search index

With the dependencies from `requirements.txt` installed:

```powershell
python .\src\ingest.py
python .\src\search_index.py build
```

## Evaluation

`artifacts/evaluation_retrieval.csv` compares six retrieval configurations.
`artifacts/evaluation_retrieval.jsonl` contains ranks for the 25 questions with
in-corpus evidence. `artifacts/evaluation_answers.jsonl` is a partial checkpoint.
Final answer-quality scoring and the presentation are still pending.

Resume answer generation from its saved checkpoint with the same Python
environment:

```powershell
python .\src\evaluate.py generation
```

Record the results before submitting.
