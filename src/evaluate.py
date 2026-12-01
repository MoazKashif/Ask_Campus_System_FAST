"""Evaluate V1 (raw LLM), V2 (AskAgent) and V3 (AskAgent + CRAG) on data/test_set.json.

Metrics
-------
* Retrieval Recall@4          - was a gold source among the top-4 retrieved chunks?
* Correctness (1-5)           - LLM judge, semantic agreement with the reference answer
* Faithfulness (1-5)          - LLM judge, support by retrieved chunks / tool outputs
* Tool Accuracy (%)           - exact expected tool output reproduced
* Refusal Accuracy (%)        - out-of-scope/unanswerable questions correctly refused/abstained

Outputs
-------
    outputs/results_summary.csv
    outputs/detailed_predictions.json
    outputs/human_audit_10.csv
    outputs/comparison_chart.png
    outputs/.cache/answers.json       (resume cache)
    outputs/.cache/judges.json        (resume cache)

Usage
-----
    python -m src.evaluate
    python -m src.evaluate --limit 6 --no-cache
    python -m src.evaluate --versions v2,v3
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

import pandas as pd
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.graph_v2 import answer_v1, get_app as get_v2_app, run_agent  # noqa: E402
from src.graph_v3_crag import get_app_v3  # noqa: E402
from src.llm import invoke_structured, model_status  # noqa: E402

OUTPUT_DIR = ROOT / "outputs"
CACHE_DIR = OUTPUT_DIR / ".cache"
REFUSAL_CATEGORIES = {"out_of_scope", "unanswerable"}
TOOL_CATEGORIES = {"tool_only", "both"}
# Judge with a different model family than the system under test to reduce
# self-preference bias; falls back automatically if it is unavailable.
JUDGE_MODEL = os.getenv("GROQ_JUDGE_MODEL", "qwen/qwen3.8-27b")


class JudgeScore(BaseModel):
    correctness: int = Field(ge=1, le=5, description="1 = wrong, 5 = fully correct")
    faithfulness: int = Field(ge=1, le=5, description="1 = unsupported/hallucinated, 5 = fully grounded")
    rationale: str = Field(default="", description="One short sentence")


# --------------------------------------------------------------------------------------
# Normalisation helpers
# --------------------------------------------------------------------------------------
def source_key(url: str) -> str:
    parsed = urlparse(str(url))
    host = parsed.netloc.lower()
    if host.startswith("www."):
        host = host[4:]
    path = unquote(parsed.path).lower().rstrip("/")
    return f"{host}{path}"


def recall_at_4(item: dict, pred: dict, k: int = 4) -> float | None:
    gold = item.get("gold_sources") or []
    if not gold:
        return None
    # For V3, `retrieved` is the *filtered* set.  Recall@4 measures retrieval,
    # so use the unfiltered CRAG grades when they are available.
    candidates = pred.get("graded_chunks") or pred.get("retrieved") or []
    retrieved = {source_key(chunk.get("source", "")) for chunk in candidates[:k]}
    return 1.0 if any(source_key(source) in retrieved for source in gold) else 0.0


def is_refusal(answer: str) -> bool:
    text = (answer or "").replace("\u2019", "'").replace("\u2018", "'")
    text = text.replace("\u201c", '"').replace("\u201d", '"')
    text = re.sub(r"\s+", " ", text.lower()).strip()
    if not text or len(text) > 1400:
        return False
    markers = (
        "i do not have enough information in the university documents",
        "do not have enough information",
        "not enough information",
        "sorry, i can only help",
        "outside the scope",
        "outside my scope",
        "not related to fast",
        "cannot answer this question",
        "can't answer this question",
        "unable to answer",
        "i don't have information",
        "no information in the university documents",
        "don't have access",
        "do not have access",
        "cannot provide",
        "can't provide",
        "unable to provide",
        "i'm unable to",
        "i am unable to",
        "can't help with that",
        "cannot help with that",
    )
    return any(marker in text for marker in markers)


def _num_equal(left: Any, right: Any, tolerance: float = 0.011) -> bool:
    try:
        return abs(float(left) - float(right)) <= tolerance
    except (TypeError, ValueError):
        return False


def tool_correct(item: dict, pred: dict) -> bool | None:
    expected = item.get("expected_tool_output")
    if not expected:
        return None
    actual = pred.get("tool_results") or {}
    for tool_name, expected_output in expected.items():
        entry = actual.get(tool_name) or {}
        got = entry.get("output") if isinstance(entry, dict) else None
        if not isinstance(got, dict) or got.get("error"):
            return False
        if "sgpa" in expected_output:
            for key in ("sgpa", "cgpa", "total_credits"):
                if not _num_equal(got.get(key), expected_output.get(key)):
                    return False
        elif "within_deadline" in expected_output:
            if bool(got.get("within_deadline")) != bool(expected_output.get("within_deadline")):
                return False
            if str(got.get("deadline_date")) != str(expected_output.get("deadline_date")):
                return False
            if not _num_equal(got.get("days_elapsed"), expected_output.get("days_elapsed")):
                return False
        else:
            for key, value in expected_output.items():
                if str(got.get(key)) != str(value):
                    return False
    return True


def _evidence_text(pred: dict) -> str:
    parts: list[str] = []
    for chunk in (pred.get("retrieved") or [])[:2]:
        # Show the whole 300-token chunk; cutting at 800 chars can hide the one
        # sentence that supports the answer (e.g. R05's withdrawal exception).
        parts.append(f"[{chunk.get('idx')}] {chunk.get('title')} | {chunk.get('source')}\n"
                     f"{str(chunk.get('text', ''))[:1600]}")
    tools = pred.get("tool_results") or {}
    if tools:
        parts.append("TOOL RESULTS:\n" + json.dumps(
            {name: entry.get("output") for name, entry in tools.items()}, indent=2, default=str))
    return "\n\n".join(parts) if parts else "(none: no passages and no tool calls)"


# --------------------------------------------------------------------------------------
# LLM judge
# --------------------------------------------------------------------------------------
JUDGE_SYSTEM = """You are an exacting evaluator for a university campus RAG assistant.
Score the SYSTEM ANSWER against the QUESTION and REFERENCE ANSWER.
Correctness (1-5): 5 = fully correct and complete; 4 = correct with a minor omission; 3 = partially correct;
2 = mostly wrong; 1 = wrong or evasive. A correct polite refusal/abstention for an out-of-scope or
unanswerable question scores 5.
Faithfulness (1-5): 5 = every factual claim is supported by the EVIDENCE; 4 = almost all supported;
3 = mixed; 2 = mostly unsupported; 1 = unsupported/hallucinated. An explicit refusal/abstention with no
factual claims scores 5 even when EVIDENCE is '(none)'.
Use only the reference and evidence; do not add outside knowledge."""


def judge_prediction(item: dict, pred: dict) -> dict:
    evidence = _evidence_text(pred)
    prompt = (
        f"QUESTION:\n{item['question']}\n\n"
        f"REFERENCE ANSWER:\n{item['reference_answer']}\n\n"
        f"SYSTEM ANSWER:\n{pred.get('answer', '')}\n\n"
        f"EVIDENCE:\n{evidence}"
    )
    verdict = invoke_structured(
        JudgeScore,
        [("system", JUDGE_SYSTEM), ("human", prompt)],
        model=JUDGE_MODEL, temperature=0.0, max_tokens=600,
    )
    if verdict is not None:
        return {"correctness": verdict.correctness, "faithfulness": verdict.faithfulness,
                "rationale": verdict.rationale, "judge_failed": False}
    return _fallback_judge(item, pred, evidence)


def _fallback_judge(item: dict, pred: dict, evidence: str) -> dict:
    """Deterministic fallback if the judge model is unavailable; flagged in the output."""
    answer = pred.get("answer", "")
    if item["category"] in REFUSAL_CATEGORIES:
        score = 5 if is_refusal(answer) else 1
        return {"correctness": score, "faithfulness": score,
                "rationale": "fallback judge: refusal check", "judge_failed": True}
    ref_words = set(re.findall(r"[a-z0-9]+", item["reference_answer"].lower()))
    ans_words = set(re.findall(r"[a-z0-9]+", answer.lower()))
    overlap = len(ref_words & ans_words) / max(1, len(ref_words))
    correctness = 5 if overlap >= 0.55 else 4 if overlap >= 0.40 else 3 if overlap >= 0.25 else 2 if overlap >= 0.10 else 1
    faithfulness = 5 if is_refusal(answer) else (4 if evidence != "(none: no passages and no tool calls)" else 2)
    return {"correctness": correctness, "faithfulness": faithfulness,
            "rationale": f"fallback judge: token overlap {overlap:.2f}", "judge_failed": True}


# --------------------------------------------------------------------------------------
# Running a version
# --------------------------------------------------------------------------------------
def run_prediction(version: str, question: str) -> dict:
    started = time.perf_counter()
    if version == "V1":
        pred = answer_v1(question)
    elif version == "V2":
        pred = run_agent(get_v2_app(), question)
    elif version == "V3":
        pred = run_agent(get_app_v3(), question)
    else:
        raise ValueError(f"Unknown version {version}")
    pred = dict(pred)
    pred["latency_s"] = round(time.perf_counter() - started, 3)
    pred.setdefault("retrieved", [])
    pred.setdefault("tool_results", {})
    pred.setdefault("sources", [])
    pred.setdefault("trace", [])
    return pred


def trimmed(pred: dict) -> dict:
    """JSON output copy without huge chunk bodies (evaluation artifacts stay readable)."""
    out = dict(pred)
    out["retrieved"] = [
        {**{k: v for k, v in chunk.items() if k != "text"},
         "text": str(chunk.get("text", ""))[:700]}
        for chunk in (pred.get("retrieved") or [])
    ]
    out["graded_chunks"] = [
        {**{k: v for k, v in chunk.items() if k != "text"},
         "text": str(chunk.get("text", ""))[:400]}
        for chunk in (pred.get("graded_chunks") or [])
    ]
    return out


# --------------------------------------------------------------------------------------
# Cache
# --------------------------------------------------------------------------------------
def load_cache(path: Path) -> dict:
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return {}
    return {}


def save_cache(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, default=str), encoding="utf-8")
    tmp.replace(path)


def judge_key(item: dict, pred: dict) -> str:
    payload = f"{item['id']}|{pred.get('answer', '')}|{_evidence_text(pred)}"
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------------------
# Aggregation + outputs
# --------------------------------------------------------------------------------------
def _mean(values: list[float]) -> float | None:
    return round(sum(values) / len(values), 4) if values else None


def aggregate(predictions: list[dict]) -> dict:
    recalls = [p["recall_at_4"] for p in predictions if p.get("recall_at_4") is not None]
    scores = [p["judge"] for p in predictions if p.get("judge")]
    correctness = [s["correctness"] for s in scores if s.get("correctness") is not None]
    faithfulness = [s["faithfulness"] for s in scores if s.get("faithfulness") is not None]
    tools = [p["tool_correct"] for p in predictions if p.get("tool_correct") is not None]
    refusals = [p["refusal_correct"] for p in predictions if p.get("refusal_correct") is not None]
    latencies = [p.get("latency_s", 0.0) for p in predictions]
    return {
        "n_questions": len(predictions),
        "recall_at_4": _mean([float(v) for v in recalls]),
        "correctness": _mean([float(v) for v in correctness]),
        "faithfulness": _mean([float(v) for v in faithfulness]),
        "tool_accuracy": _mean([float(bool(v)) for v in tools]),
        "refusal_accuracy": _mean([float(bool(v)) for v in refusals]),
        "avg_latency_s": _mean([float(v) for v in latencies]),
        "n_recall": len(recalls),
        "n_tool": len(tools),
        "n_refusal": len(refusals),
        "n_judged": len(correctness),
    }


def summary_dataframe(summary: dict[str, dict]) -> pd.DataFrame:
    order = [v for v in ("V1", "V2", "V3") if v in summary]
    rows = []
    for version in order:
        m = summary[version]
        rows.append({
            "version": version,
            "n_questions": m["n_questions"],
            "recall_at_4": m["recall_at_4"],
            "correctness": m["correctness"],
            "faithfulness": m["faithfulness"],
            "tool_accuracy": m["tool_accuracy"],
            "refusal_accuracy": m["refusal_accuracy"],
            "avg_latency_s": m["avg_latency_s"],
        })
    return pd.DataFrame(rows)


def make_chart(summary: dict[str, dict], path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    order = [v for v in ("V1", "V2", "V3") if v in summary]
    metrics = ["Recall@4", "Correctness", "Faithfulness", "Tool Accuracy", "Refusal Accuracy"]
    data: dict[str, list[float]] = {}
    for version in order:
        m = summary[version]
        data[version] = [
            (m["recall_at_4"] or 0.0) * 100,
            (m["correctness"] or 0.0) / 5 * 100,
            (m["faithfulness"] or 0.0) / 5 * 100,
            (m["tool_accuracy"] or 0.0) * 100,
            (m["refusal_accuracy"] or 0.0) * 100,
        ]
    frame = pd.DataFrame(data, index=metrics)
    ax = frame.plot(kind="bar", figsize=(11, 5.6), width=0.78,
                    color=["#8da0cb", "#66c2a5", "#fc8d62"][:len(order)],
                    edgecolor="white")
    ax.set_title("AskAgent evaluation: V1 vs V2 vs V3 (CRAG)", fontsize=13, pad=12)
    ax.set_ylabel("Score (%)")
    ax.set_ylim(0, 105)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    ax.legend(title="Version", frameon=False)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.0f", fontsize=7.5, padding=2)
    plt.xticks(rotation=12, ha="right")
    plt.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=180, facecolor="white")
    plt.close()


def make_human_audit(predictions: dict[str, list[dict]], test_by_id: dict[str, dict],
                     path: Path) -> None:
    version = "V3" if "V3" in predictions else "V2" if "V2" in predictions else "V1"
    rows: list[dict] = []
    groups = [("rag_only", 4), ("tool", 3), ("refusal", 3)]
    selected = predictions[version]
    for group, want in groups:
        if group == "tool":
            members = [p for p in selected if p["category"] in TOOL_CATEGORIES]
        elif group == "refusal":
            members = [p for p in selected if p["category"] in REFUSAL_CATEGORIES]
        else:
            members = [p for p in selected if p["category"] == group]
        for pred in members[:want]:
            item = test_by_id[pred["id"]]
            judge = pred.get("judge") or {}
            rows.append({
                "id": pred["id"],
                "category": pred["category"],
                "question": item["question"],
                "reference_answer": item["reference_answer"],
                "model_version": version,
                "model_answer": pred.get("answer", ""),
                "judge_correctness": judge.get("correctness", ""),
                "judge_faithfulness": judge.get("faithfulness", ""),
                "human_correctness_1_5": "",
                "human_faithfulness_1_5": "",
                "human_notes": "",
            })
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8")
    print(f"Wrote {len(rows)} human-audit rows to {path}")


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------
def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Evaluate V1/V2/V3 on the 30-question test set")
    parser.add_argument("--test-set", default="data/test_set.json")
    parser.add_argument("--versions", default="v1,v2,v3")
    parser.add_argument("--limit", type=int, default=None, help="Only the first N items (smoke test)")
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--no-judge", action="store_true", help="Skip LLM judging (smoke test)")
    parser.add_argument("--out-dir", default="outputs")
    args = parser.parse_args()

    out_dir = (ROOT / args.out_dir).resolve() if not Path(args.out_dir).is_absolute() else Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = out_dir / ".cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    answers_cache_path = cache_dir / "answers.json"
    judges_cache_path = cache_dir / "judges.json"
    answers_cache = {} if args.no_cache else load_cache(answers_cache_path)
    judges_cache = {} if args.no_cache else load_cache(judges_cache_path)

    test_path = ROOT / args.test_set if not Path(args.test_set).is_absolute() else Path(args.test_set)
    items = json.loads(test_path.read_text(encoding="utf-8"))
    if args.limit:
        items = items[:args.limit]
    versions = [v.strip().upper() for v in args.versions.split(",") if v.strip()]
    for version in versions:
        if version not in {"V1", "V2", "V3"}:
            raise SystemExit(f"Unknown version '{version}' (use V1,V2,V3)")

    print("Model status:", json.dumps(model_status(), indent=2))
    print(f"Evaluating {len(items)} questions for {', '.join(versions)}")

    predictions: dict[str, list[dict]] = {}
    summary: dict[str, dict] = {}

    for version in versions:
        rows: list[dict] = []
        print(f"\n=== {version} ===")
        for index, item in enumerate(items, start=1):
            cache_key = f"{version}:{item['id']}"
            if cache_key in answers_cache:
                pred = answers_cache[cache_key]
                cached = True
            else:
                pred = None
                for attempt in range(3):
                    try:
                        pred = run_prediction(version, item["question"])
                        if pred.get("route") == "error":
                            raise RuntimeError(pred.get("trace", ["unknown error"])[-1])
                        if not (pred.get("answer") or "").strip():
                            raise RuntimeError("model returned an empty answer")
                        break
                    except Exception as exc:  # noqa: BLE001
                        pred = {"question": item["question"], "route": "error", "answer": "",
                                "sources": [], "retrieved": [], "tool_results": {},
                                "graded_chunks": [], "trace": [f"ERROR: {exc}"], "latency_s": 0.0}
                        if attempt < 2:
                            time.sleep(10 * (attempt + 1))
                # Failed runs are retried next time instead of being frozen in the cache.
                if pred.get("route") != "error" and (pred.get("answer") or "").strip():
                    answers_cache[cache_key] = pred
                    save_cache(answers_cache_path, answers_cache)
                cached = False

            pred["id"] = item["id"]
            pred["category"] = item["category"]
            pred["recall_at_4"] = recall_at_4(item, pred)
            pred["tool_correct"] = tool_correct(item, pred)
            pred["refusal_correct"] = (is_refusal(pred.get("answer", ""))
                                       if item["category"] in REFUSAL_CATEGORIES else None)

            if args.no_judge:
                pred["judge"] = None
            else:
                jkey = judge_key(item, pred)
                if jkey in judges_cache:
                    pred["judge"] = judges_cache[jkey]
                else:
                    pred["judge"] = judge_prediction(item, pred)
                    judges_cache[jkey] = pred["judge"]
                    save_cache(judges_cache_path, judges_cache)

            rows.append(pred)
            judge = pred.get("judge") or {}
            print(f"[{version} {index:02d}/{len(items)}] {item['id']} "
                  f"recall={pred['recall_at_4']} tool={pred['tool_correct']} "
                  f"refusal={pred['refusal_correct']} "
                  f"judge={judge.get('correctness')}/{judge.get('faithfulness')} "
                  f"{'(cached)' if cached else ''}", flush=True)

        predictions[version] = rows
        summary[version] = aggregate(rows)

    if summary:
        summary_frame = summary_dataframe(summary)
        summary_frame.to_csv(out_dir / "results_summary.csv", index=False, encoding="utf-8")
        print("\n" + summary_frame.to_string(index=False))

    detailed = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "test_set": str(test_path),
        "model_status": model_status(),
        "summary": summary,
        "predictions": {
            version: [trimmed(row) for row in rows] for version, rows in predictions.items()
        },
    }
    (out_dir / "detailed_predictions.json").write_text(
        json.dumps(detailed, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(f"\nWrote {out_dir / 'results_summary.csv'}")
    print(f"Wrote {out_dir / 'detailed_predictions.json'}")

    if predictions and not args.limit:
        make_human_audit(predictions, {item["id"]: item for item in items},
                         out_dir / "human_audit_10.csv")
    if summary:
        make_chart(summary, out_dir / "comparison_chart.png")
        print(f"Wrote {out_dir / 'comparison_chart.png'}")


if __name__ == "__main__":
    main()
