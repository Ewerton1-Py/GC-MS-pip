# Scientific Writing Assistant

A local Python desktop application for researchers who need to process scientific papers, extract structured information from Results and Discussion sections, compare literature, and generate conservative pre-writing drafts.

> **This tool is designed to assist scientific reading, extraction, comparison, and pre-writing. It should not be used to generate unsupported scientific claims. All AI outputs must be checked against the original source text.**

---

## What This Tool Does

- Import one or more scientific PDFs
- Automatically detect sections (Abstract, Methods, Results, Discussion, etc.)
- Chunk Results and Discussion sections into LLM-sized pieces
- Extract structured information (what was measured, sample, method, main result, interpretation, limitations, overinterpretation risk, compounds, isotopes, quantitative values, evidence sentences)
- Domain-specific extraction for meteorite and organic geochemistry (GC-MS, GC-C-IRMS, carbonyl compounds, amino acids, PAHs, δ13C, δD, δ15N, etc.)
- Display a literature matrix of all extracted information
- Compare multiple papers for common/conflicting findings
- Generate conservative manuscript-style draft paragraphs with citation placeholders
- Export to CSV, Markdown, DOCX, and JSON
- All processing is local — no data leaves your machine

## What This Tool Does NOT Do

- It does not search for papers (you import PDFs manually)
- It does not generate references or citations (only placeholders)
- It does not verify scientific facts
- It does not replace critical reading of source papers
- It does not perform statistical analysis
- It is not a general-purpose writing assistant

---

## Requirements

- Python 3.10 or higher
- [Ollama](https://ollama.ai) for local LLM (optional — mock mode available for testing)

## Installation

```bash
# 1. Clone or download this project
cd scientific-writing-assistant

# 2. Create a virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate       # Linux/macOS
# .venv\Scripts\activate        # Windows

# 3. Install dependencies
pip install -r requirements.txt
```

### Install Ollama

```bash
# Linux/macOS
curl -fsSL https://ollama.ai/install.sh | sh

# Then pull a model (choose one):
ollama pull llama3.1
ollama pull mistral
ollama pull qwen2.5
ollama pull deepseek-r1
ollama pull phi4
```

---

## Configuration

Edit `config.yaml` before running:

```yaml
llm:
  model: llama3.1          # any Ollama model name
  base_url: "http://localhost:11434"
  timeout: 120
  mock_mode: false         # set true to test without Ollama

chunking:
  max_chunk_size: 2000     # max characters per chunk sent to LLM

database:
  path: "data/database/papers.db"
```

**To test without Ollama:** set `mock_mode: true` — the app returns canned responses.

---

## Running the Application

```bash
cd scientific-writing-assistant
python app/main.py
```

Or from the project root:
```bash
python -m app.main
```

---

## Workflow

### Step 1 — Import Papers (Tab 1)
Click **Import PDF(s)** and select your PDFs. The app extracts text, detects sections, and saves everything locally. You can import multiple papers.

### Step 2 — Review Sections (Tab 2)
Select a paper to see detected sections. Check which sections to include in extraction. Results and Discussion are pre-selected. You can preview section text.

### Step 3 — Run Extraction (Tab 3)
Select a paper and click **Run Extraction**. The app sends each chunk to your local LLM and extracts structured JSON. You can edit extracted fields manually.

### Step 4 — Review Literature Matrix (Tab 4)
All extractions appear in a filterable table. Each row shows: paper, section, sample, method, compounds, isotopes, main result, interpretation, limitations, and overinterpretation risk.

### Step 5 — Compare Papers (Tab 5)
Select rows in the Literature Matrix, then go to Compare Papers. The LLM compares common/conflicting findings, methodological differences, and relevance to a manuscript.

### Step 6 — Generate Draft (Tab 6)
Select extraction rows in the Matrix, provide a topic, and click **Generate Draft Paragraph**. The draft uses conservative hedged language and includes citation placeholders like `[Paper: filename, section, chunk_N]`.

### Step 7 — Export (Tab 7)
Export your literature matrix (CSV), summaries (Markdown), or drafts (DOCX, JSON).

---

## Running Tests

```bash
cd scientific-writing-assistant
python -m pytest tests/ -v
```

Tests use mock mode and do not require Ollama.

---

## Project Structure

```
scientific-writing-assistant/
├── app/
│   ├── main.py                      Entry point
│   ├── gui/                         PySide6 GUI tabs
│   ├── ingestion/                   PDF loading, text cleaning, section detection
│   ├── chunking/                    Section-level chunker
│   ├── llm/                         Ollama client, prompts, JSON validators
│   ├── extraction/                  Structured extractor, domain-specific extractors
│   ├── database/                    SQLite models, DB manager, migrations
│   ├── export/                      CSV, Markdown, DOCX exporters
│   └── utils/                       Config loader, logger
├── data/
│   ├── papers/                      Place PDFs here (or import via GUI)
│   ├── outputs/                     Exported files
│   └── database/                    SQLite database (auto-created)
├── tests/                           Unit tests (no LLM required)
├── config.yaml                      Configuration
└── requirements.txt
```

---

## Supported Models (via Ollama)

| Model | Notes |
|-------|-------|
| `llama3.1` | Good balance of quality and speed |
| `mistral` | Fast, good for structured extraction |
| `qwen2.5` | Strong at JSON output |
| `deepseek-r1` | Strong reasoning |
| `phi4` | Lightweight |

The model name is configurable in `config.yaml`. No model is hard-coded.

---

## Limitations

- Section detection is rule-based and may fail on unusual PDF layouts or two-column formats
- Scanned PDFs (images) cannot be processed — the text layer must exist
- LLM extraction quality depends on the model and chunk quality
- The app does not handle PDFs with complex mathematical notation well
- Long papers may produce many chunks; processing time scales with chunk count
- The LLM may occasionally miss information or misidentify the risk level

---

## AI Hallucination Warning

**Large language models can generate plausible-sounding but incorrect text.**

This tool instructs the model to write "not reported" when information is absent and to flag overinterpretation risk. However, errors may still occur. **Always verify every extracted field against the original source paper before using it in any manuscript.**

The draft builder uses hedged language ("suggests", "is consistent with", "may indicate") but the generated text must be critically reviewed by a domain expert before inclusion in any scientific publication.

---

## License

MIT License. See LICENSE file.
