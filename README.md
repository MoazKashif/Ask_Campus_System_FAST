# AskAgent — FAST-NUCES Lahore Campus Assistant

Agentic RAG assistant for **Option 1, Track 1 (Campus Assistant)** of AI4009 Generative AI.
It answers student questions from the scraped FAST‑NUCES corpus — academic policy, programs, FYP, fees,
scholarships, the academic calendar, admissions, faculty/staff profiles, news and research labs — computes
GPA/CGPA and academic deadlines with deterministic Python tools, refuses out-of-scope questions, verifies its own
answers, and adds **Corrective RAG (CRAG — Yan et al., 2024)** as the Part C paper extension.

## Stack

| Component | Implementation |
|---|---|
| LLM | Groq via `langchain-groq` (requested: `llama-3.3-70b-versatile` main, `llama-3.1-8b-instant` fast) |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` |
| Vector DB | persistent ChromaDB in `./chroma_db` (1,111 chunks from 173 documents, rebuilt by `src/ingest.py`) |
| Orchestration | LangGraph |
| UI | Streamlit |

### Model roles and automatic fallback

`src/llm.py` keeps the four model roles separate, each overridable from `.env`:

| Role | Variable | Default | Used for |
|---|---|---|---|
| Main | `GROQ_MAIN_MODEL` | `llama-3.3-70b-versatile` | routing, retrieval query rewriting, tool planning |
| Fast | `GROQ_FAST_MODEL` | `llama-3.1-8b-instant` | CRAG chunk grading, claim verification |
| Answer | `GROQ_ANSWER_MODEL` | main model | the final cited answer (V1/V2/V3) |
| Judge | `GROQ_JUDGE_MODEL` | main model in code, `qwen/qwen3.8-27b` for the reported run | evaluation scoring |

The requested Llama names stay the defaults. On every start the live Groq model list is checked; if
the key does not expose a model (as with the free account used here, which returns
`model_not_found: 404` for both Llama ids), the best available chat model is used instead. A model
whose **daily token budget** is exhausted also triggers a switch, so a long evaluation keeps running
instead of dying on `tokens per day (TPD)`.

## Quick start

```powershell
# 1. Activate the environment
.\.venv\Scripts\Activate.ps1

# 2. Add your key
Copy-Item .env.example .env
# edit .env and set GROQ_API_KEY=...

# 3. Build the vector store (chroma_db/ is git-ignored, so it must be rebuilt once)
#    The scraped corpus is already committed in data/raw_docs.jsonl, so only run
#    the scraper if you want to refresh the source pages.
# python -m src.scraper
python -m src.ingest

# 4. Build the 30-question test set
python data\build_testset.py

# 5. Run the assistant / graphs
python -m src.graph_v2 --ask "What CGPA is needed to avoid academic warning?"
python -m src.graph_v3_crag --ask "Can I withdraw from a course on November 20, 2026?"

# 6. Evaluate V1 vs V2 vs V3
python -m src.evaluate

# 7. Launch the UI
streamlit run app.py
```

> If the embedding model is already in the local Hugging Face cache, `src/ingest.py` loads it with
> `local_files_only=True` and skips Hub revalidation entirely, so startup cannot stall on
> `429 Too Many Requests` retries. `HF_HUB_OFFLINE`/`TRANSFORMERS_OFFLINE` are set as well; set them to
> `0` *and* remove the cached snapshot to force a fresh online download (add `HF_TOKEN` in `.env` to
> avoid anonymous rate limits).

## Design

| Version | Pipeline |
|---|---|
| **V1** | Raw LLM: one prompt, no retrieval, no tools (baseline). |
| **V2** | LangGraph: `router` → (`retrieval` → `tool` if needed) → `answer_verifier`; citation checking loops back to retrieval at most twice. |
| **V3** | V2 + **Corrective RAG**: after retrieval a fast grader labels every chunk relevant/irrelevant, irrelevant chunks are dropped, and if none survive the query is rewritten in formal policy terms and retrieval is retried (max 2). If it still fails, the answer is the fixed abstention sentence. |

### Why CRAG (Yan et al., 2024)

Plain RAG answers from whatever the vector store returns, even when the top-4 chunks are only
keyword neighbours (faculty pages, news, transport notices). CRAG adds a lightweight retrieval
evaluator *before* generation: chunks that do not support the question are removed, a wrong
retrieval is corrected by rewriting the query, and a genuinely unsupported question is refused
instead of answered from noise. In the reported run the benefit shows up in answer quality rather
than in refusal counts: V3 improves correctness and faithfulness over plain V2 while both versions
refuse all six negative questions, and V2's raw Recall@4 is marginally higher — so the gain comes
from grading the retrieved context, not from retrieving more gold documents.

## Evaluation protocol

`data/test_set.json` contains 30 questions, built by `data/build_testset.py`:

| Category | Count | What it tests |
|---|---|---|
| `rag_only` | 14 | document facts: attendance, warning, add/drop, withdrawal, FYP, fees, scholarships, calendar, admission |
| `tool_only` | 4 | GPA/CGPA calculator with grades and credits supplied |
| `both` | 6 | policy + date arithmetic (add/drop window, refund tiers, registration window, withdrawal cutoff) |
| `out_of_scope` | 3 | weather, sports trivia, coding help → must be politely refused |
| `unanswerable` | 3 | campus topic missing from the corpus (mess menu, enrollment count, private phone) → must abstain |

* `gold_sources` are the real URLs taken from `data/raw_docs.jsonl`; the builder fails if any URL is
  not in the corpus.
* `expected_tool_output` is produced by actually running `src/tools.py`, so it cannot drift.
* Metrics: **Recall@4** (a gold source among the top-4 retrieved chunks), **Correctness** and
  **Faithfulness** (1–5 LLM judge with reference answer and evidence), **Tool Accuracy** (exact
  reproduction of the expected tool output), **Refusal Accuracy** (correct refusal/abstention on the
  six negative questions) and average latency.
* Answers are cached in `outputs/.cache/`; failed runs are retried instead of being frozen.
* The judge receives the full ~300-token text of the top-2 retrieved chunks (not a truncated prefix),
  so a supporting sentence late in a chunk is not hidden from it.

## Results

Reported run of 2026-12-01 (`python -m src.evaluate --no-cache`, 30 questions, judge
`qwen/qwen3.8-27b`). Tool and refusal accuracy are shown as percentages; `results_summary.csv`
stores them as fractions (0.9 = 90%):

| Version | Recall@4 | Correctness | Faithfulness | Tool Acc. | Refusal Acc. | Avg latency |
|---|---|---|---|---|---|---|
| V1 raw LLM | 0.00 | 2.80 / 5 | 2.53 / 5 | 0% | 67% | 1.2 s |
| V2 AskAgent | 0.85 | 4.53 / 5 | 4.60 / 5 | 90% | 100% | 14.9 s |
| V3 AskAgent + CRAG | 0.80 | 4.67 / 5 | 4.97 / 5 | 90% | 100% | 15.7 s |

* V3 gives the best answer quality: +0.13 correctness and +0.37 faithfulness over V2, with the same
  tool and refusal accuracy, for +0.8 s per question.
* V2 retrieves one more gold source within the top 4 (17/20 vs 16/20); CRAG's gain is therefore in
  chunk selection and answer grounding, not raw recall.
* No judge call fell back to the heuristic scorer in this run (0/90).

Data note: the `R05` reference answer was corrected to include rule 4.24's unavoidable-circumstances
exception (the older prospectus states the rule without it), and `gold_sources` now lists both
documents.

## Files

| Path | Purpose |
|---|---|
| `src/scraper.py` | corpus builder (already run; writes `data/raw_docs.jsonl`) |
| `src/ingest.py` | 300-token chunks / 50 overlap → `chroma_db` |
| `src/tools.py` | `calculate_gpa_cgpa`, `calculate_academic_date` |
| `src/llm.py` | Groq model resolution, retries, structured-output fallbacks |
| `src/graph_v2.py` | router + retrieval + tool + answer/verifier agents |
| `src/graph_v3_crag.py` | V2 + chunk grading, query rewriting, strict CRAG abstention |
| `data/build_testset.py` | builds `data/test_set.json` (14 rag / 10 tool / 6 refusal) |
| `src/evaluate.py` | Recall@4, LLM-judge correctness & faithfulness, tool/refusal accuracy |
| `app.py` | Streamlit chat UI with full trace |

## Outputs

* `outputs/graph_v2.png`, `outputs/graph_v3_crag.png` — LangGraph diagrams
* `outputs/results_summary.csv` — metrics table for V1/V2/V3
* `outputs/detailed_predictions.json` — every answer, trace, retrieval and judge score
* `outputs/human_audit_10.csv` — 10 stratified questions for manual scoring
* `outputs/comparison_chart.png` — grouped bar chart
* `outputs/eval_run.log` — console log of the reported evaluation run

## Notes

* `data/raw_docs.jsonl` is preserved exactly as scraped and is never modified by the evaluation code.
* `gold_sources` in `data/test_set.json` are validated against the real URLs in the corpus.
* `outputs/.cache/` stores resumable answer/judge caches (safe to delete).
