# RAG Studio

A desktop studio for finding the best retrieval-augmented generation (RAG)
settings for your own PDFs, and then using them: ask questions across a library
of documents and get answers that name the PDF, the page and the passage they
came from, with the passage highlighted on the rendered page.

Runs locally with [Ollama](https://ollama.com), or answers with Claude through
the API or a Claude subscription. English and Czech interface.

![Ask: a question and a follow-up, each answered with numbered citations. The cited page is open on the right with the passage highlighted, and the sources the model was given but did not cite are listed below it](screenshots/ask.png)

## What it does

- **Library.** Import PDFs, `.txt` and `.md` files. Read the extracted text next
  to the rendered page. Any stretch of text maps to its page and highlight.
- **Chunking Lab.** Try chunking strategies (fixed, recursive, sentence,
  paragraph, heading, semantic) and sizes on a document and see the chunks
  redraw as you change them.

  ![The Chunking Lab: recursive chunks of 304 tokens drawn over the text in alternating colours, with the selected chunk underlined and its page, raw span and section shown on the right next to the chunk statistics](screenshots/chunking.png)

- **Playground.** Run one question through the whole pipeline (query rewriting,
  routing, dense / BM25 / hybrid retrieval, MMR, reranking, context assembly,
  the answer) and see what each stage found, took and cost.
- **Eval sets.** Generate test questions from your documents with a model,
  each with evidence quoted word for word from the source. A question whose
  quote cannot be found in the text is rejected, never scored. Edit them, split
  them into train and test, and score retrieval with recall, MRR, nDCG and more,
  with bootstrap confidence intervals.
- **Experiments.** Sweep a grid of settings over an eval set, compare runs
  pairwise, find the leader and the cost/quality Pareto front, confirm the
  winner on the test split, and make it the active configuration. Optionally a
  judge model grades the answers (faithfulness, correctness, citations).

  ![Experiments: twelve runs of a sweep plotted as recall against context tokens with 95 % confidence intervals, and the table of runs with the best one, the Pareto front and a verdict for each of the others](screenshots/experiments.png)

- **Ask.** Conversations across the whole library with the active
  configuration. Follow-up questions are rewritten to stand alone, answers
  stream in, and every citation opens the page with the passage highlighted.
  Which PDF, page and passage a citation means is worked out by the app from
  the sources it gave the model, never taken from the model's text.

## Requirements

- Windows 10 or 11 with Microsoft Edge WebView2 (part of Windows 11).
- Python 3.13.
- [Ollama](https://ollama.com) for local embeddings and answers. The defaults
  are `bge-m3` (embeddings) and `qwen3:8b` (answers):

      ollama pull bge-m3
      ollama pull qwen3:8b

  BM25 retrieval works without Ollama. Dense and hybrid retrieval need an
  embedding model.
- Optional, to use Claude:
  - the [Claude Code](https://claude.com/claude-code) CLI signed in to a Claude
    subscription, or
  - a Claude API key, entered in Settings (it is kept in Windows Credential
    Manager) or set as `ANTHROPIC_API_KEY`.

PDFs need a text layer: scanned pages without one are refused (there is no OCR).

## Install and run

The virtual environment lives outside the project folder:

    python -m venv %LOCALAPPDATA%\RagStudio\venv
    %LOCALAPPDATA%\RagStudio\venv\Scripts\python.exe -m pip install -r requirements.txt

Then double-click **`RAG Studio.pyw`**, or from a terminal:

    %LOCALAPPDATA%\RagStudio\venv\Scripts\python.exe -m ragstudio            the window
    %LOCALAPPDATA%\RagStudio\venv\Scripts\python.exe -m ragstudio --browser  the same UI in your browser

A first session: import a few PDFs in **Library**, pick models in **Models**,
build an index in **Playground** and ask it something. To tune the settings,
generate an eval set and run an experiment. **Make active** on the winning run
gives Ask mode its configuration.

## Privacy and cost

- Everything the app stores (database, imported file copies, caches, logs) is
  in `%LOCALAPPDATA%\RagStudio`, or in `RAGSTUDIO_HOME` if that is set.
- With Ollama, nothing leaves your machine.
- With a Claude backend, the text a step needs is sent to Anthropic, through
  the API or through the Claude Code CLI:
  - an answer sends the question and the retrieved passages,
  - generating eval questions sends document sections,
  - routing summaries send a digest of each document,
  - the judge gets the sources and the answers.

  **Measure with Claude** in the Chunking Lab sends a document's text to
  Claude's free token counter.
- Anything billed to the Claude API shows an estimate first and runs only once
  you confirm it. Every model call is logged with its tokens and cost, and the
  day's spend is shown in the status bar. Prices are in `data/pricing.json`.

## Development

    %LOCALAPPDATA%\RagStudio\venv\Scripts\python.exe -m pytest

`RAGSTUDIO_DEBUG=1` opens the window with developer tools. With `--browser`
you get the browser's own.

The backend is FastAPI and uvicorn running in-process, shown in a pywebview
window. The frontend is Preact + htm loaded as plain ES modules: no build step
and no Node. Data is SQLite with hand-written migrations, PDFs go through
pypdfium2, and retrieval is brute-force numpy.

## License

This project's own code is MIT, see [LICENSE](LICENSE). Nothing it depends on
is strong copyleft, and a few dependencies are worth knowing about before
building anything distributable from it:

| | license | matters because |
|---|---|---|
| **Preact + htm**, vendored in `ragstudio/web/vendor/` | MIT, Apache-2.0 | they ship inside this repository, so their notices do too: [THIRD_PARTY_LICENSES.txt](ragstudio/web/vendor/THIRD_PARTY_LICENSES.txt) |
| **pypdfium2** and the PDFium binary in its wheel | BSD-3-Clause / Apache-2.0, plus FreeType, ICU, libjpeg-turbo, libpng, zlib and others | all permissive, but a bundled build has to carry their notices, which the wheel lists under `licenses/` |
| **certifi**, pulled in by httpx | MPL-2.0 | weak, file-level copyleft: changes to certifi's own files would have to be shared, and using it unchanged asks nothing |
| fastapi, starlette, uvicorn, pydantic, httpx, numpy, pywebview, pythonnet, keyring, anthropic, python-multipart | MIT / BSD / Apache-2.0 | permissive |

Publishing this repository is unaffected. What is distributed here is RAG
Studio's own source and the two vendored libraries with their notices. The
Python packages arrive on your machine from PyPI under their own terms, and
WebView2 is Microsoft's runtime, part of Windows, used but never bundled.

The line to watch is a frozen build. A PyInstaller `.exe` would embed all of
the above, which every license here allows as long as the notices travel with
it. The alternatives that would have changed that were left out on purpose:
PyMuPDF (AGPL-3.0) for PDFs and Qt (LGPL-3.0) for the window.
`TestForbiddenImports` in `tests/test_forbidden_imports.py` keeps them out.
