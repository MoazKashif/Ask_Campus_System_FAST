"""AskAgent V3 - V2 + Corrective RAG (CRAG, Yan et al., 2024).

What the paper extension adds
-----------------------------
After retrieval, a fast grader (`llama-3.1-8b-instant`, or the best available
fast Groq model) labels every retrieved chunk as relevant / irrelevant.  Only
relevant chunks reach the answer agent.  If *no* chunk survives, the query is
rewritten into formal university-policy terminology and retrieval is retried
(at most twice).  If it still fails, the answer agent receives an empty context
and must return the exact abstention sentence.

Graph diagram: outputs/graph_v3_crag.png

Usage
-----
    python -m src.graph_v3_crag
    python -m src.graph_v3_crag --ask "Can I withdraw from a course on 20 November 2026?"
"""
from __future__ import annotations

import argparse
from functools import lru_cache

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from src.graph_v2 import (
    AgentState, SearchQuery, _utf8_console, answer_verifier_agent,
    export_graph_png, refuse_node, retrieval_agent, route_after_router,
    route_after_verifier, router_agent, run_agent, tool_agent,
)
from src.llm import FAST_MODEL, MAIN_MODEL, invoke_structured

MAX_CRAG_RETRIES = 2


class ChunkGrade(BaseModel):
    idx: int = Field(description="Passage number exactly as shown")
    relevant: bool = Field(description="True only if the passage directly helps answer the question")
    reason: str = Field(default="", description="Short justification")


class ChunkGrades(BaseModel):
    grades: list[ChunkGrade]


GRADER_SYSTEM = """You grade retrieved passages for a university campus assistant.
For each passage decide whether it contains information that directly helps answer the QUESTION.
Mark relevant=true when the passage states a rule, date, fee, program fact, policy, faculty/staff detail
(name, title, department, email, degrees, research area) or campus fact needed by the question.
Mark relevant=false for passages on a different topic, navigation text, or passages that merely repeat a
keyword without answering the question. A faculty profile IS relevant when the question asks about a person
or the faculty; it is irrelevant only for unrelated policy questions. Be strict. Return one grade per
passage number."""

REWRITE_SYSTEM = """You rewrite a student's question into a precise search query for official university
policy documents. Use formal academic-policy vocabulary (e.g. "course withdrawal deadline", "tuition fee
refund policy", "academic warning minimum CGPA"). Keep dates and program names. Do not answer the question."""


def grade_chunks_node(state: AgentState) -> dict:
    chunks = state.get("retrieved", [])
    if not chunks:
        return {"graded_chunks": [], "retrieved": [],
                "trace": ["crag: no chunks to grade"]}

    passages = "\n\n".join(
        f"[{c['idx']}] {c['title']} | {c['source']}\n{c['text'][:1100]}" for c in chunks
    )
    verdict = invoke_structured(
        ChunkGrades,
        [("system", GRADER_SYSTEM),
         ("human", f"QUESTION: {state['question']}\n\nPASSAGES:\n{passages}")],
        model=FAST_MODEL, temperature=0.0, max_tokens=1200,
    )

    by_idx = {c["idx"]: c for c in chunks}
    graded: list[dict] = []
    seen: set[int] = set()
    if verdict is not None:
        for grade in verdict.grades:
            chunk = by_idx.get(grade.idx)
            if chunk is None or grade.idx in seen:
                continue
            seen.add(grade.idx)
            graded.append({**chunk, "relevant": bool(grade.relevant),
                           "reason": grade.reason or ("relevant" if grade.relevant else "irrelevant")})
    # A missed chunk is kept (conservative) so a partial grader response cannot
    # silently remove useful evidence.
    for chunk in chunks:
        if chunk["idx"] not in seen:
            graded.append({**chunk, "relevant": True, "reason": "not graded; kept conservatively"})

    relevant = [g for g in graded if g["relevant"]]
    for new_idx, chunk in enumerate(relevant, start=1):
        chunk["idx"] = new_idx
    retrieved = [{k: v for k, v in chunk.items() if k not in ("relevant", "reason")}
                 for chunk in relevant]
    grade_summary = ", ".join(f"[{g['idx']}]={'yes' if g['relevant'] else 'no'}" for g in graded)
    return {"graded_chunks": graded, "retrieved": retrieved,
            "trace": [f"crag: graded {len(chunks)} chunks -> {len(relevant)} relevant ({grade_summary})"]}


def rewrite_query_node(state: AgentState) -> dict:
    attempts = state.get("crag_retries", 0) + 1
    previous = state.get("search_query") or state.get("question", "")
    verdict = invoke_structured(
        SearchQuery,
        [("system", REWRITE_SYSTEM),
         ("human", f"QUESTION: {state['question']}\nPREVIOUS QUERY: {previous}\n"
                   "Write a DIFFERENT query using formal university policy terms and synonyms. "
                   "Do not repeat the previous query.")],
        model=MAIN_MODEL, temperature=0.0, max_tokens=300,
    )
    if verdict and verdict.query.strip():
        query = verdict.query.strip()
    else:
        query = f"{state['question']} official university policy rules regulations deadline"
    if query.lower() == previous.lower():
        query = f"{query} handbook section schedule code"
    return {"crag_retries": attempts, "forced_query": query, "search_query": query,
            "trace": [f"crag: rewrite {attempts}/{MAX_CRAG_RETRIES} -> '{query}'"]}


def crag_abstain_node(state: AgentState) -> dict:
    return {"retrieved": [], "graded_chunks": state.get("graded_chunks", []),
            "force_abstain": True, "needs_retry": False,
            "trace": ["crag: 0 relevant chunks after retries -> abstain"]}


def route_after_grading(state: AgentState) -> str:
    if state.get("retrieved"):
        return "tool_agent" if state.get("route") == "both" else "answer_verifier_agent"
    if state.get("crag_retries", 0) < MAX_CRAG_RETRIES:
        return "rewrite_query_node"
    # CRAG discarded every passage but the question also needed a deterministic
    # calculation: keep that computation and let the answerer abstain only on the
    # document part.
    if state.get("route") == "both":
        return "tool_agent"
    return "crag_abstain_node"


def build_graph_v3():
    graph = StateGraph(AgentState)
    graph.add_node("router_agent", router_agent)
    graph.add_node("refuse", refuse_node)
    graph.add_node("retrieval_agent", retrieval_agent)
    graph.add_node("grade_chunks_node", grade_chunks_node)
    graph.add_node("rewrite_query_node", rewrite_query_node)
    graph.add_node("crag_abstain_node", crag_abstain_node)
    graph.add_node("tool_agent", tool_agent)
    graph.add_node("answer_verifier_agent", answer_verifier_agent)

    graph.add_edge(START, "router_agent")
    graph.add_conditional_edges("router_agent", route_after_router,
                                {"retrieval_agent": "retrieval_agent",
                                 "tool_agent": "tool_agent", "refuse": "refuse"})
    graph.add_edge("retrieval_agent", "grade_chunks_node")
    graph.add_conditional_edges("grade_chunks_node", route_after_grading,
                                {"tool_agent": "tool_agent",
                                 "answer_verifier_agent": "answer_verifier_agent",
                                 "rewrite_query_node": "rewrite_query_node",
                                 "crag_abstain_node": "crag_abstain_node"})
    graph.add_edge("rewrite_query_node", "retrieval_agent")
    graph.add_edge("tool_agent", "answer_verifier_agent")
    graph.add_edge("crag_abstain_node", "answer_verifier_agent")
    graph.add_conditional_edges("answer_verifier_agent", route_after_verifier,
                                {"retry": "retrieval_agent", "end": END})
    graph.add_edge("refuse", END)
    return graph.compile()


@lru_cache(maxsize=1)
def get_app_v3():
    return build_graph_v3()


def main() -> None:
    _utf8_console()
    parser = argparse.ArgumentParser()
    parser.add_argument("--ask", default=None, help="Run one question through V3 and print the trace")
    parser.add_argument("--png", default="outputs/graph_v3_crag.png")
    args = parser.parse_args()
    app = get_app_v3()
    export_graph_png(app, args.png)
    if args.ask:
        state = run_agent(app, args.ask)
        print("\n".join(state.get("trace", [])))
        print("\nANSWER:\n" + state.get("answer", ""))


if __name__ == "__main__":
    main()
