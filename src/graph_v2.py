"""AskAgent V2 - agentic RAG for the FAST-NUCES Lahore Campus Assistant (LangGraph).

Agents
------
router_agent          classify: rag_only | tool_only | both | out_of_scope
retrieval_agent       rewrite question -> search query, retrieve top-4 chunks (Chroma)
tool_agent            extract structured args, run deterministic tools
                      (runs *after* retrieval when route == "both")
answer_verifier_agent grounded answer with [n] citations + source list, claim
                      verification, loop back to retrieval on failure (max 2 retries)

The graph diagram is exported to outputs/graph_v2.png.

Usage
-----
    python -m src.graph_v2
    python -m src.graph_v2 --ask "What CGPA is needed to avoid academic warning?"
"""
from __future__ import annotations

import argparse
import json
import operator
import re
import sys
from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Any, Literal, Optional, TypedDict

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from src import tools as campus_tools
from src.ingest import embed_query, get_collection
from src.llm import ANSWER_MODEL, FAST_MODEL, MAIN_MODEL, invoke_structured, invoke_text

TOP_K = 4
MAX_VERIFY_RETRIES = 2

ABSTAIN_MESSAGE = "I do not have enough information in the university documents to answer this."
REFUSAL_MESSAGE = ("Sorry, I can only help with FAST-NUCES (Lahore campus) questions covered by the "
                   "university documents: academic rules, programs, FYP, fees, scholarships, the academic "
                   "calendar, admissions, faculty/staff profiles, and GPA/deadline calculations. "
                   "Could you ask something along those lines?")

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "outputs"


# --------------------------------------------------------------------------------------
# Structured-output schemas
# --------------------------------------------------------------------------------------
class RouteDecision(BaseModel):
    route: Literal["rag_only", "tool_only", "both", "out_of_scope"]
    reason: str = Field(description="One short sentence justifying the route")


class SearchQuery(BaseModel):
    query: str = Field(description="Keyword-rich search query for university policy documents")


class CourseItem(BaseModel):
    name: str = ""
    credits: float
    grade: str


class GPAArgs(BaseModel):
    courses: list[CourseItem]
    prev_cgpa: Optional[float] = None
    prev_credits: Optional[int] = None


class DateArgs(BaseModel):
    query_date: str = Field(description="YYYY-MM-DD date being checked")
    anchor_date: str = Field(description="YYYY-MM-DD date the window starts from")
    window_days: int = Field(description="Allowed days after the anchor date (inclusive)")


class ToolPlan(BaseModel):
    gpa: Optional[GPAArgs] = None
    date: Optional[DateArgs] = None
    note: str = ""


class VerifierVerdict(BaseModel):
    supported: bool
    unsupported_claims: list[str] = Field(default_factory=list)
    suggested_search_query: str = ""


# --------------------------------------------------------------------------------------
# State
# --------------------------------------------------------------------------------------
class AgentState(TypedDict, total=False):
    question: str
    today: str
    route: str
    route_reason: str
    search_query: str
    forced_query: Optional[str]
    retrieved: list[dict]
    tool_results: dict
    answer: str
    sources: list[dict]
    verified: bool
    verifier_feedback: str
    needs_retry: bool
    force_abstain: bool
    retries: int
    # CRAG fields (populated only by graph_v3_crag)
    crag_retries: int
    graded_chunks: list[dict]
    trace: Annotated[list[str], operator.add]


# --------------------------------------------------------------------------------------
# Retrieval
# --------------------------------------------------------------------------------------
@lru_cache(maxsize=1)
def _collection():
    return get_collection()


def retrieve(query: str, k: int = TOP_K) -> list[dict]:
    res = _collection().query(query_embeddings=[embed_query(query)], n_results=k,
                              include=["documents", "metadatas", "distances"])
    out = []
    for i, (doc, meta, dist) in enumerate(zip(res["documents"][0], res["metadatas"][0],
                                              res["distances"][0]), start=1):
        out.append({"idx": i, "text": doc, "doc_id": meta.get("doc_id"), "title": meta.get("title"),
                    "source": meta.get("source"), "date": meta.get("date"), "distance": float(dist)})
    return out


def retrieve_multi(queries: list[str], k: int = TOP_K) -> list[dict]:
    """Search with several queries and keep the best-scoring unique chunks.

    The LLM rewrite can drift away from the student's wording (for example it
    drops "FYP" while expanding "final year project"), so the original question
    is always searched as well.  Deduplication is by (document, text prefix) and
    the merged list is re-ranked by cosine distance.
    """
    merged: dict[tuple, dict] = {}
    for query in dict.fromkeys(q for q in queries if q and q.strip()):
        for chunk in retrieve(query, k):
            key = (chunk.get("doc_id"), str(chunk.get("text", ""))[:80])
            if key not in merged or chunk["distance"] < merged[key]["distance"]:
                merged[key] = chunk
    ranked = sorted(merged.values(), key=lambda c: c["distance"])[:k]
    for i, chunk in enumerate(ranked, start=1):
        chunk["idx"] = i
    return ranked


def format_context(chunks: list[dict], max_chars: int = 1400) -> str:
    if not chunks:
        return "(no passages)"
    return "\n\n".join(
        f"[{c['idx']}] {c['title']} | {c['source']} | dated {c['date']}\n{c['text'][:max_chars]}"
        for c in chunks
    )


# --------------------------------------------------------------------------------------
# Router agent
# --------------------------------------------------------------------------------------
ROUTER_SYSTEM = """You are the router of AskAgent, a campus assistant for FAST-NUCES (Lahore campus).
Documents cover: academic rules (attendance, warning/probation, withdrawal, repeat, summer, freeze),
grading scale, degree programs and credit requirements, FYP rules and deadlines, admission policy and
schedule, fee structure and refund policy, scholarships, academic calendar, code of conduct, QEC,
news and events, research labs, and the faculty/staff directory (names, titles, departments, emails,
degrees, research areas).
Tools: (1) GPA/CGPA calculator, (2) academic date calculator (days/weeks elapsed, within a deadline window).

Choose exactly one route:
- rag_only: needs facts from the documents only.
- tool_only: everything needed for a calculation is already in the question (e.g. grades and credits given).
- both: needs document facts AND a calculation (e.g. "Can I still withdraw on 15 March?" needs the rule and
  semester dates from documents, then a date calculation; or a GPA question that needs a minimum CGPA rule).
- out_of_scope: unrelated to this university/campus (weather, general trivia, coding help, other universities,
  personal advice) -> will be politely declined. Questions that are university-related but simply not covered
  by the documents are NOT out_of_scope; route them to rag_only so the answerer can abstain properly."""


def _heuristic_route(question: str) -> RouteDecision:
    low = question.lower()
    if any(marker in low for marker in (
        "weather", "capital of", "recipe", "stock price", "who won", "write a python",
        "write code", "other university", "netflix", "movie recommendation",
    )):
        return RouteDecision(route="out_of_scope", reason="heuristic: unrelated topic")
    has_grade = bool(re.search(r"\b(A\+|A-|A|B\+|B-|B|C\+|C-|C|D\+|D|F)\b", question))
    calc_words = any(w in low for w in ("gpa", "cgpa", "sgpa", "credit", "grade"))
    date_words = any(w in low for w in ("deadline", "within", "days", "weeks", "withdraw",
                                        "refund", "registration", "class", "semester"))
    has_date = bool(re.search(r"\b(20\d{2})\b", question))
    if has_grade and calc_words:
        return RouteDecision(route="tool_only", reason="heuristic: grades and credits supplied")
    if date_words and has_date:
        return RouteDecision(route="both", reason="heuristic: policy date calculation")
    return RouteDecision(route="rag_only", reason="heuristic: document question")


def _looks_campus_related(question: str) -> bool:
    low = question.lower()
    unrelated = ("weather", "fifa", "world cup", "recipe", "python function", "linked list",
                 "stock price", "capital of", "movie", "netflix", "celebrity")
    if any(marker in low for marker in unrelated):
        return False
    campus = ("fast", "nu.edu", "campus", "student", "semester", "course", "hostel", "program",
              "university", "fee", "admission", "fyp", "cgpa", "gpa", "credit", "exam",
              "attendance", "scholarship", "lahore", "degree", "transcript", "faculty", "professor",
              "lecturer", "instructor", "dr.", "phd", "hod", "department", "research lab", "staff")
    if any(marker in low for marker in campus):
        return True
    # Person queries often name a title without any other campus keyword ("Who is Dr Maryam Bashir?").
    return bool(re.search(r"\b(dr|prof)\.?\s+[a-z]", low))


def router_agent(state: AgentState) -> dict:
    verdict = invoke_structured(
        RouteDecision,
        [("system", ROUTER_SYSTEM),
         ("human", f"Today is {state['today']}.\nQuestion: {state['question']}")],
        model=MAIN_MODEL,
    )
    if verdict is None:
        verdict = _heuristic_route(state["question"])
    route, reason = verdict.route, verdict.reason
    # Keep genuinely campus-related but undocumented questions inside the RAG path so
    # the system abstains from the documents instead of claiming they are off-topic.
    if route == "out_of_scope" and _looks_campus_related(state["question"]):
        route = "rag_only"
        reason = f"{reason} (campus-related; routed to document retrieval for a grounded abstention)"
    return {"route": route, "route_reason": reason,
            "trace": [f"router -> {route} ({reason})"]}


def refuse_node(state: AgentState) -> dict:
    return {"answer": REFUSAL_MESSAGE, "sources": [], "verified": True, "retrieved": [],
            "tool_results": {}, "force_abstain": True, "needs_retry": False,
            "trace": ["refused: out of scope"]}


# --------------------------------------------------------------------------------------
# Retrieval agent
# --------------------------------------------------------------------------------------
def retrieval_agent(state: AgentState) -> dict:
    forced = state.get("forced_query")
    if forced:
        query = forced
    else:
        feedback = state.get("verifier_feedback", "")
        prompt = (f"Question: {state['question']}\n"
                  + (f"A previous search failed. Feedback: {feedback}\nTry different terms.\n"
                     if feedback else "")
                  + "Rewrite as a concise, keyword-rich search query using formal university policy terminology.\n"
                    "Use only the facts in the question: never add a university name, campus, year or "
                    "document title that the question does not mention.")
        verdict = invoke_structured(
            SearchQuery,
            [("system", "You write search queries for a university policy corpus."), ("human", prompt)],
            model=FAST_MODEL, max_tokens=300,
        )
        query = verdict.query.strip() if verdict and verdict.query.strip() else state["question"]
    chunks = retrieve_multi([query, state["question"]])
    return {"search_query": query, "retrieved": chunks, "forced_query": None,
            "trace": [f"retrieval: query='{query}' (+original question) -> {len(chunks)} chunks "
                      f"({', '.join(str(c['title'])[:30] for c in chunks)})"]}


# --------------------------------------------------------------------------------------
# Tool agent
# --------------------------------------------------------------------------------------
TOOL_SYSTEM = """You extract arguments for two deterministic tools from a student question.
GPA tool args: courses (name, credits, grade in A+,A,A-,B+,B,B-,C+,C,C-,D+,D,F,FA), optional prev_cgpa and prev_credits.
Date tool args: query_date, anchor_date, window_days (inclusive) - all as YYYY-MM-DD / integer.
Rules:
- Fill only the tool(s) the question needs; leave the other null.
- Resolve relative dates using TODAY. If a date has no year, use the year of the semester in the context.
- For add/drop use window_days=14 from the first day of classes. For fee-refund tiers use the day limits stated
  in the context (10, 15, 20 or 30 days).
- For withdrawal deadlines, anchor_date is the first day of classes of the semester in the context and window_days
  is the number of days from that day to the last day of classes stated in the context.
- Dates may be written as "August 17, 2026"; always output YYYY-MM-DD.
- If an argument cannot be determined, return null for that tool and explain in note.
Return a JSON object with keys gpa, date and note."""


def _extract_dates(text: str) -> list[tuple[int, date]]:
    found: list[tuple[int, date]] = []
    months = {name.lower(): i for i, name in enumerate(
        ["January", "February", "March", "April", "May", "June", "July", "August",
         "September", "October", "November", "December"], start=1)}
    for match in re.finditer(r"\b(20\d{2})-(\d{2})-(\d{2})\b", text):
        try:
            found.append((match.start(), date(int(match.group(1)), int(match.group(2)),
                                              int(match.group(3)))))
        except ValueError:
            pass
    month_re = r"(January|February|March|April|May|June|July|August|September|October|November|December)"
    for match in re.finditer(month_re + r"\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+(20\d{2})", text, flags=re.I):
        try:
            found.append((match.start(), date(int(match.group(3)), months[match.group(1).lower()],
                                              int(match.group(2)))))
        except ValueError:
            pass
    return sorted(found, key=lambda item: item[0])


CREDIT_TOKEN_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:-|\s)?\s*credit(?:s|(?:\s+hours))?\b", re.I)
GRADE_TOKEN_RE = re.compile(r"(?<![A-Za-z])(?-i:(A\+|A-|A|B\+|B-|B|C\+|C-|C|D\+|D|FA|F|W))(?![A-Za-z])")
PREV_CREDIT_RE = re.compile(r"(?:over|completed|earned|prior|previous|carrying)\s+(?:a\s+)?$", re.I)


def _clause_pairs(clause: str) -> list[dict]:
    credits = [float(m.group(1)) for m in CREDIT_TOKEN_RE.finditer(clause)
               if not PREV_CREDIT_RE.search(clause[max(0, m.start() - 40):m.start()])]
    grades = [m.group(1).upper() for m in GRADE_TOKEN_RE.finditer(clause)]
    if len(credits) == len(grades):
        return [{"credits": c, "grade": g} for c, g in zip(credits, grades)]
    # Uneven clause: fall back to pairing the shortest list in order.
    return [{"credits": c, "grade": g} for c, g in zip(credits, grades)]


def _course_pairs(question: str) -> list[dict]:
    """Pair every grade with its credit count clause by clause.

    Real questions use both word orders ("Database Systems (4 credits, B+)" and
    "an A in a 3-credit course"), and leave trailing commas inside parentheses.
    Splitting on clause punctuation (after flattening commas inside brackets) and
    then zipping credits with grades inside each clause is exact; a pure proximity
    match would hand "4-credit course graded A+" the following "3-credit".
    """
    text = re.sub(r"\(([^()]*)\)", lambda m: "(" + m.group(1).replace(",", " ") + ")", question)
    pairs: list[dict] = []
    orphan_credits: list[float] = []
    for clause in re.split(r"[,;.\n]", text):
        clause = re.sub(r"\band\b", " ", clause, flags=re.I)
        clause_pairs = _clause_pairs(clause)
        credits = [float(m.group(1)) for m in CREDIT_TOKEN_RE.finditer(clause)
                   if not PREV_CREDIT_RE.search(clause[max(0, m.start() - 40):m.start()])]
        grades = [m.group(1).upper() for m in GRADE_TOKEN_RE.finditer(clause)]
        if grades and not credits and orphan_credits:
            for grade in grades:
                pairs.append({"credits": orphan_credits.pop(0), "grade": grade})
            continue
        if credits and not grades:
            orphan_credits.extend(credits)
            continue
        pairs.extend(clause_pairs)
    for credit in orphan_credits:
        pairs.append({"credits": credit, "grade": "A"})
    return pairs


def _heuristic_tool_args(question: str) -> dict[str, dict]:
    """Conservative deterministic fallback when the LLM plan cannot be parsed."""
    plan: dict[str, dict] = {}
    courses = _course_pairs(question)
    if courses and "gpa" in question.lower():
        prev_cgpa_match = re.search(
            r"(?:previous|prev|prior|current)\s+(?:cgpa|gpa)\s*(?:of|is|:|=)?\s*([0-3](?:\.\d+)?)",
            question, flags=re.I)
        prev_credits_match = re.search(
            r"(?:over|with|completed|earned)\s+(\d+)\s*(?:credit|credits|credit\s+hours|cr)\b",
            question, flags=re.I)
        args: dict[str, Any] = {"courses": courses}
        if prev_cgpa_match and prev_credits_match:
            args["prev_cgpa"] = float(prev_cgpa_match.group(1))
            args["prev_credits"] = int(prev_credits_match.group(1))
        plan["gpa"] = args

    dates = _extract_dates(question)
    if len(dates) == 2:
        window = None
        low = question.lower()
        if "two weeks" in low or "two-week" in low or "first two weeks" in low:
            window = 14
        else:
            match = re.search(r"(?:within|upto|up to|first)\s+(?:the\s+)?(\d+)\s*(?:-|\s)?day", low)
            if match:
                window = int(match.group(1))
            else:
                match = re.search(r"(\d+)\s*(?:-|\s)?day", low)
                if match:
                    window = int(match.group(1))
        if window is not None:
            plan["date"] = {"query_date": dates[1][1].isoformat(),
                            "anchor_date": dates[0][1].isoformat(),
                            "window_days": window}
    return plan


def _align_date_window(question: str, args: dict) -> dict:
    """Correct the common off-by-one in LLM date extraction.

    When the question supplies the end date (e.g. "last day of classes is
    December 4 ... classes began August 17"), window_days is the exact number of
    days between the two dates.  Models often count inclusively and return 110
    instead of 109.
    """
    low = question.lower()
    has_end_marker = any(marker in low for marker in (
        "last day of classes", "last day of the classes", "registration runs from",
        "registration is from", "from january", "from august",
    ))
    if not has_end_marker:
        return args
    dates = [d for _, d in _extract_dates(question)]
    if len(dates) < 2:
        return args
    try:
        anchor = date.fromisoformat(args["anchor_date"])
        query = date.fromisoformat(args["query_date"])
    except (KeyError, TypeError, ValueError):
        return args
    later = sorted(d for d in dates if d > query)
    if not later:
        return args
    window = (later[0] - anchor).days
    if 0 <= window <= 365:
        return {**args, "window_days": window}
    return args


def tool_agent(state: AgentState) -> dict:
    ctx = format_context(state.get("retrieved", [])[:TOP_K], max_chars=1100)
    plan = invoke_structured(
        ToolPlan,
        [("system", TOOL_SYSTEM),
         ("human", f"TODAY: {state['today']}\nQUESTION: {state['question']}\n\nCONTEXT:\n{ctx}")],
        model=MAIN_MODEL,
    )
    results: dict[str, Any] = {}
    note = ""
    if plan is not None:
        note = plan.note
        if plan.gpa is not None and plan.gpa.courses:
            args = {"courses": [c.model_dump() for c in plan.gpa.courses],
                    "prev_cgpa": plan.gpa.prev_cgpa, "prev_credits": plan.gpa.prev_credits}
            results["calculate_gpa_cgpa"] = {
                "args": args, "output": campus_tools.run_tool("calculate_gpa_cgpa", args)}
        if plan.date is not None:
            args = _align_date_window(state["question"], plan.date.model_dump())
            results["calculate_academic_date"] = {
                "args": args, "output": campus_tools.run_tool("calculate_academic_date", args)}

    if not results:
        # The planner returned nothing usable (common with small models).  Fall back
        # to deterministic extraction rather than silently answering without a tool.
        heuristic = _heuristic_tool_args(state["question"])
        note = note or "structured plan produced no tool call"
        if "gpa" in heuristic:
            results["calculate_gpa_cgpa"] = {
                "args": heuristic["gpa"],
                "output": campus_tools.run_tool("calculate_gpa_cgpa", heuristic["gpa"]),
            }
        if "date" in heuristic:
            date_args = _align_date_window(state["question"], heuristic["date"])
            results["calculate_academic_date"] = {
                "args": date_args,
                "output": campus_tools.run_tool("calculate_academic_date", date_args),
            }
        if results:
            note = f"{note}; deterministic extraction used"

    if not results:
        return {"tool_results": {}, "trace": [f"tool_agent: no tool applied ({note or 'no arguments'})"]}
    summary = json.dumps({k: v["output"] for k, v in results.items()}, default=str)[:500]
    return {"tool_results": results,
            "trace": [f"tool_agent: {', '.join(results)} -> {summary}"]}


# --------------------------------------------------------------------------------------
# Answer + verifier agent
# --------------------------------------------------------------------------------------
ANSWER_SYSTEM = f"""You are AskAgent, a campus assistant for FAST-NUCES (Lahore campus) students, faculty and staff.
Answer ONLY from the numbered CONTEXT passages and the TOOL RESULTS provided.
Scope:
- Anything the passages state is in scope: academic rules, programs, FYP, admissions, fees, calendar,
  scholarships, QEC, news and events, research labs, and the faculty/staff directory (name, title,
  department, email, degrees, research areas).
Rules:
- EVERY sentence that states a fact from the passages MUST end with its passage number, e.g. [1] or [2][3].
  An answer without citation markers is invalid.
- For a person, report exactly what the passages state. If passages disagree on a title or role (different
  editions/dates), report both and prefer the most recent document, citing both.
- State TOOL RESULTS numbers exactly as computed and say they were computed by the campus calculator tool.
- If TOOL RESULTS contain a computed result, you MUST report it. Do not abstain when a tool result answers the
  calculation; combine it with the policy rule from the context when available.
- Policy rules are often negative ("students are not allowed to ..."). Report the rule exactly as written:
  never turn a prohibition into a permission and never add exceptions that the passages do not state.
- If the CONTEXT only covers a related topic (for example freezing, add/drop or warning when the question
  asks about withdrawal), state that the documents do not answer the question instead of inferring a rule.
- Do not assume facts the question does not state (for example, do not assume the student is in the first semester).
- Never substitute a similar detail for a missing one (for example, do not give an email when a personal phone
  number was asked for). If the context and tool results do not contain the answer, reply with exactly:
  {ABSTAIN_MESSAGE}
- Be concise (at most about 150 words). Do NOT write a sources list; it is appended automatically.
- Never use outside knowledge."""

VERIFIER_SYSTEM = """You are a strict fact-checker. Given an ANSWER, the numbered CONTEXT passages and TOOL RESULTS,
check every factual claim in the answer. A claim is supported only if a passage or tool result states it or
directly entails it. Ignore the trailing 'Sources:' list. If the answer abstains ('I do not have enough
information...'), mark supported=true. If unsupported, list the claims and suggest a better search query."""


def _tool_block(tool_results: dict) -> str:
    if not tool_results:
        return "(none)"
    return json.dumps({k: v.get("output") for k, v in tool_results.items()}, indent=2, default=str)


def _verifier_context(draft: str, chunks: list[dict], limit: int = 3) -> str:
    """Only the passages the draft actually cites (or the first three) for the fact-check.

    Keeps the verifier prompt small enough for the free Groq tier without hiding
    the evidence behind the claims being checked.
    """
    cited = [c for c in chunks if f"[{c['idx']}]" in draft]
    return format_context((cited or chunks)[:limit], max_chars=900)


def _normalize_citations(text: str) -> str:
    """Force clean ASCII citation markers.

    Some models emit full-width 【1】/［1］ or source-line markers such as
    ``[1†L1-L4]``.  Normalise all of them to plain ``[1]``.
    """
    text = text.replace("【", "[").replace("】", "]")
    text = text.replace("［", "[").replace("］", "]")
    text = re.sub(r"\[(\d+)\s*[†‡][^\]]*\]", r"[\1]", text)
    return text


def build_sources(answer: str, chunks: list[dict]) -> list[dict]:
    used: set[int] = set()
    for match in re.finditer(r"\[(\d+)(?:\s*[†‡][^\]]*)?(?:[,\s]+\d+(?:\s*[†‡][^\]]*)?)*\]", answer):
        used.update(int(n) for n in re.findall(r"\d+", match.group(0).split("†")[0]))
    used = sorted(used)
    by_idx = {c["idx"]: c for c in chunks}
    seen, out = set(), []
    for n in used:
        c = by_idx.get(n)
        if c and (c["source"] not in seen):
            seen.add(c["source"])
            out.append({"idx": n, "title": c["title"], "source": c["source"],
                        "date": c["date"], "doc_id": c["doc_id"]})
    return out


def render_answer(answer: str, sources: list[dict]) -> str:
    if not sources:
        return answer
    return answer + "\n\nSources:\n" + "\n".join(
        f"[{s['idx']}] {s['title']} - {s['source']}" for s in sources)


def _strip_sources_block(text: str) -> str:
    return re.sub(r"\n\s*\**Sources:?\**\s*\n.*$", "", text, flags=re.I | re.S).strip()


def _ensure_citations(draft: str, chunks: list[dict]) -> str:
    """Add passage markers when a model ignores the citation instruction.

    Small models sometimes write a correct but uncited answer.  One cheap repair
    call fixes it without redoing the whole answer; the sources list is then
    built from the repaired text.
    """
    if not chunks or re.search(r"\[\d+\]", draft):
        return draft
    repaired = invoke_text(
        [("system", "You add citation markers to an existing answer. Keep the wording unchanged and "
                    "return only the answer, with each factual sentence ending in its passage number "
                    "such as [1] or [2][3]."),
         ("human", f"ANSWER:\n{draft}\n\nPASSAGES:\n"
                   f"{format_context(chunks[:4], max_chars=1000)}")],
        model=FAST_MODEL, temperature=0.0, max_tokens=700,
    )
    repaired = _normalize_citations(_strip_sources_block(repaired))
    return repaired if re.search(r"\[\d+\]", repaired) else draft


def _tool_answer(tool_results: dict) -> str:
    """Deterministic answer when the calculator is the only evidence.

    A small model sometimes abstains even with a valid tool result, so questions
    that need no document passage are answered straight from the computed output.
    """
    parts: list[str] = []
    for entry in tool_results.values():
        out = entry.get("output") or {}
        if "sgpa" in out:
            total = out.get("total_credits") or 0
            cumulative = out.get("cumulative_credits") or total
            parts.append(f"Your SGPA for this semester is {out['sgpa']:.2f} over {total:g} credit hours.")
            if cumulative > total:
                parts.append(f"Including your previous record, your CGPA is {out['cgpa']:.2f} over "
                             f"{cumulative:g} cumulative credit hours.")
            else:
                parts.append(f"With no previous record, your CGPA is also {out['cgpa']:.2f}.")
        elif "within_deadline" in out:
            verdict = "Yes" if out.get("within_deadline") else "No"
            parts.append(f"{verdict} — {out.get('explanation', '')}".strip())
    if not parts:
        return ""
    return " ".join(parts) + " These values were computed by the campus calculator tool."


def answer_verifier_agent(state: AgentState) -> dict:
    chunks = state.get("retrieved", [])
    tools_out = state.get("tool_results", {})

    if state.get("force_abstain") or (not chunks and not tools_out):
        return {"answer": ABSTAIN_MESSAGE, "sources": [], "verified": True,
                "needs_retry": False, "trace": ["answer: no relevant context -> abstain"]}

    if not chunks and tools_out:
        deterministic = _tool_answer(tools_out)
        if deterministic:
            return {"answer": deterministic, "sources": [], "verified": True,
                    "needs_retry": False,
                    "trace": ["answer: deterministic tool result (no passage needed)"]}

    retry_note = ""
    if state.get("verifier_feedback"):
        retry_note = ("\nA previous draft had unsupported claims: " + state["verifier_feedback"]
                      + "\nFix them using only the context, or abstain.")
    human = (f"Today is {state['today']}.\nQUESTION: {state['question']}\n\n"
             f"CONTEXT:\n{format_context(chunks, max_chars=1100)}\n\n"
             f"TOOL RESULTS:\n{_tool_block(tools_out)}{retry_note}")
    messages = [("system", ANSWER_SYSTEM), ("human", human)]
    draft = invoke_text(messages, model=ANSWER_MODEL, temperature=0.1, max_tokens=1400)
    draft = _normalize_citations(_strip_sources_block(draft))
    if not draft:
        draft = invoke_text(messages, model=ANSWER_MODEL, temperature=0.1, max_tokens=2200)
        draft = _normalize_citations(_strip_sources_block(draft))

    if not draft or draft.startswith(ABSTAIN_MESSAGE[:40]):
        return {"answer": ABSTAIN_MESSAGE, "sources": [], "verified": True,
                "needs_retry": False, "trace": ["answer: abstained"]}

    draft = _ensure_citations(draft, chunks)

    verdict = invoke_structured(
        VerifierVerdict,
        [("system", VERIFIER_SYSTEM),
         ("human", f"ANSWER:\n{draft}\n\nCONTEXT:\n"
                   f"{_verifier_context(draft, chunks)}"
                   f"\n\nTOOL RESULTS:\n{_tool_block(tools_out)}")],
        model=FAST_MODEL, max_tokens=900,
    )
    supported = True if verdict is None else verdict.supported
    sources = build_sources(draft, chunks)
    retries = state.get("retries", 0)
    can_retry = retries < MAX_VERIFY_RETRIES and state.get("route") != "tool_only"

    if supported:
        return {"answer": render_answer(draft, sources), "sources": sources, "verified": True,
                "needs_retry": False, "verifier_feedback": "",
                "trace": [f"verifier: supported (retries used: {retries})"]}

    claims = "; ".join(verdict.unsupported_claims)[:500] if verdict else "claim check failed"
    if can_retry:
        suggested = (verdict.suggested_search_query.strip() if verdict else "")
        return {"answer": render_answer(draft, sources), "sources": sources, "verified": False,
                "needs_retry": True, "retries": retries + 1, "verifier_feedback": claims,
                "forced_query": suggested or None,
                "trace": [f"verifier: UNSUPPORTED -> retry {retries + 1}/{MAX_VERIFY_RETRIES}: {claims}"]}
    caveat = "Note: some statements could not be fully verified against the university documents.\n\n"
    return {"answer": render_answer(caveat + draft, sources), "sources": sources, "verified": False,
            "needs_retry": False,
            "trace": [f"verifier: unsupported after {retries} retries -> returning with caveat"]}


# --------------------------------------------------------------------------------------
# Routing functions + graph
# --------------------------------------------------------------------------------------
def route_after_router(state: AgentState) -> str:
    return {"rag_only": "retrieval_agent", "both": "retrieval_agent",
            "tool_only": "tool_agent", "out_of_scope": "refuse"}.get(
        state.get("route", "rag_only"), "retrieval_agent")


def route_after_retrieval(state: AgentState) -> str:
    return "tool_agent" if state.get("route") == "both" else "answer_verifier_agent"


def route_after_verifier(state: AgentState) -> str:
    return "retry" if state.get("needs_retry") else "end"


def build_graph():
    graph = StateGraph(AgentState)
    graph.add_node("router_agent", router_agent)
    graph.add_node("refuse", refuse_node)
    graph.add_node("retrieval_agent", retrieval_agent)
    graph.add_node("tool_agent", tool_agent)
    graph.add_node("answer_verifier_agent", answer_verifier_agent)
    graph.add_edge(START, "router_agent")
    graph.add_conditional_edges("router_agent", route_after_router,
                                {"retrieval_agent": "retrieval_agent",
                                 "tool_agent": "tool_agent", "refuse": "refuse"})
    graph.add_conditional_edges("retrieval_agent", route_after_retrieval,
                                {"tool_agent": "tool_agent",
                                 "answer_verifier_agent": "answer_verifier_agent"})
    graph.add_edge("tool_agent", "answer_verifier_agent")
    graph.add_conditional_edges("answer_verifier_agent", route_after_verifier,
                                {"retry": "retrieval_agent", "end": END})
    graph.add_edge("refuse", END)
    return graph.compile()


@lru_cache(maxsize=1)
def get_app():
    return build_graph()


def initial_state(question: str) -> AgentState:
    return {
        "question": question,
        "today": date.today().isoformat(),
        "retries": 0,
        "crag_retries": 0,
        "forced_query": None,
        "verifier_feedback": "",
        "needs_retry": False,
        "force_abstain": False,
        "retrieved": [],
        "tool_results": {},
        "graded_chunks": [],
        "trace": [],
    }


def run_agent(app, question: str) -> dict:
    return app.invoke(initial_state(question), {"recursion_limit": 60})


# --------------------------------------------------------------------------------------
# V1 baseline: raw LLM, no retrieval, no tools
# --------------------------------------------------------------------------------------
def answer_v1(question: str) -> dict:
    text = invoke_text(
        [("system", "You are a helpful assistant answering questions from students of FAST-NUCES "
                    "(National University of Computer and Emerging Sciences), Lahore campus. "
                    "Answer from your own knowledge, concisely."),
         ("human", question)],
        model=ANSWER_MODEL, temperature=0.1, max_tokens=1200,
    )
    return {"question": question, "route": "v1_llm_only", "answer": text, "sources": [],
            "retrieved": [], "tool_results": {}, "graded_chunks": [],
            "trace": ["v1: raw LLM answer (no retrieval, no tools)"]}


# --------------------------------------------------------------------------------------
# Graph diagram export
# --------------------------------------------------------------------------------------
def _save_fallback_png(graph, out: Path) -> None:
    """Offline fallback: render the graph with matplotlib if mermaid.ink is unreachable."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    nodes = list(graph.nodes)
    edges = [(edge.source, edge.target) for edge in graph.edges]
    depth: dict[str, int] = {node: 0 for node in nodes}
    for _ in range(len(nodes)):
        for source, target in edges:
            if source in depth and target in depth:
                depth[target] = max(depth[target], depth[source] + 1)
    layers: dict[int, list[str]] = {}
    for node in nodes:
        layers.setdefault(depth.get(node, 0), []).append(node)

    positions: dict[str, tuple[float, float]] = {}
    for level, members in layers.items():
        for i, node in enumerate(members):
            positions[node] = (i - (len(members) - 1) / 2, -level * 1.5)

    fig, ax = plt.subplots(figsize=(max(8, 2.4 * max(len(m) for m in layers.values())),
                                    1.8 * max(1, len(layers))))
    for node, (x, y) in positions.items():
        ax.add_patch(FancyBboxPatch((x - 0.85, y - 0.28), 1.7, 0.56,
                                    boxstyle="round,pad=0.04,rounding_size=0.12",
                                    linewidth=1.2, edgecolor="#2b5d8a", facecolor="#e8f1fa"))
        ax.text(x, y, node.replace("_", "\n"), ha="center", va="center", fontsize=8.5)
    for source, target in edges:
        if source in positions and target in positions:
            x1, y1 = positions[source]
            x2, y2 = positions[target]
            ax.add_patch(FancyArrowPatch((x1, y1 - 0.28), (x2, y2 + 0.28),
                                         arrowstyle="-|>", mutation_scale=12,
                                         linewidth=1.0, color="#444444",
                                         connectionstyle="arc3,rad=0.08"))
    ax.autoscale()
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(out, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def export_graph_png(app, path: str) -> str:
    """Export the LangGraph diagram as PNG (mermaid.ink, with an offline fallback)."""
    out = Path(path)
    if not out.is_absolute():
        out = ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    graph = app.get_graph()
    try:
        data = graph.draw_mermaid_png()
        if data[:8] == b"\x89PNG\r\n\x1a\n":
            out.write_bytes(data)
            print(f"Saved graph diagram to {out}")
            return str(out)
        raise ValueError("mermaid renderer did not return a PNG")
    except Exception as exc:  # noqa: BLE001
        _save_fallback_png(graph, out)
        print(f"mermaid.ink unavailable ({exc}); wrote local fallback diagram to {out}")
        return str(out)


def _utf8_console() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


def main() -> None:
    _utf8_console()
    parser = argparse.ArgumentParser()
    parser.add_argument("--ask", default=None, help="Run one question through V2 and print the trace")
    parser.add_argument("--png", default="outputs/graph_v2.png")
    args = parser.parse_args()
    app = get_app()
    export_graph_png(app, args.png)
    if args.ask:
        state = run_agent(app, args.ask)
        print("\n".join(state.get("trace", [])))
        print("\nANSWER:\n" + state.get("answer", ""))


if __name__ == "__main__":
    main()
