"""AskAgent Streamlit demo - Campus Assistant for FAST-NUCES Lahore.

Run:
    streamlit run app.py

Sidebar: choose V1 (raw LLM), V2 (AskAgent) or V3 (AskAgent + CRAG).
Every answer has an expandable trace: routing, retrieval grades, tool calls and sources.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

if __name__ == "__main__":
    # `python app.py` runs this script bare: every st.* call then fires without a
    # ScriptRunContext, session state is dropped and nothing is served. Re-launch
    # through the Streamlit CLI so the command behaves the way it looks.
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx

        _in_streamlit = get_script_run_ctx(suppress_warning=True) is not None
    except Exception:
        _in_streamlit = False

    if not _in_streamlit:
        import subprocess

        sys.exit(
            subprocess.call(
                [sys.executable, "-m", "streamlit", "run", str(Path(__file__).resolve()), *sys.argv[1:]]
            )
        )

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.graph_v2 import answer_v1, get_app as get_v2_app, run_agent  # noqa: E402
from src.graph_v3_crag import get_app_v3  # noqa: E402
from src.llm import model_status  # noqa: E402

st.set_page_config(page_title="AskAgent | FAST-NUCES Lahore", page_icon="ðŸŽ“", layout="wide")


@st.cache_resource(show_spinner=False)
def v2_app():
    return get_v2_app()


@st.cache_resource(show_spinner=False)
def v3_app():
    return get_app_v3()


def run_query(version: str, question: str) -> dict:
    try:
        if version == "V1":
            return answer_v1(question)
        if version == "V2":
            return run_agent(v2_app(), question)
        if version == "V3":
            return run_agent(v3_app(), question)
        raise ValueError(f"Unknown version {version}")
    except Exception as exc:  # noqa: BLE001 - show a useful message instead of a stack trace
        return {
            "question": question,
            "route": "error",
            "answer": f"**Request failed:** {exc}",
            "sources": [],
            "retrieved": [],
            "graded_chunks": [],
            "tool_results": {},
            "trace": [f"ERROR: {type(exc).__name__}: {exc}"],
        }


def render_trace(payload: dict) -> None:
    with st.expander("Trace, retrieval grades, tool calls and sources", expanded=False):
        route = payload.get("route", "n/a")
        reason = payload.get("route_reason", "")
        st.markdown(f"**Route:** `{route}`" + (f" â€” {reason}" if reason else ""))
        if payload.get("search_query"):
            st.markdown(f"**Search query:** `{payload['search_query']}`")

        trace = payload.get("trace") or []
        if trace:
            st.markdown("**Agent trace**")
            st.code("\n".join(str(line) for line in trace), language="text")

        graded = payload.get("graded_chunks") or []
        if graded:
            st.markdown("**CRAG chunk grades**")
            frame = pd.DataFrame([
                {"#": g.get("idx"), "relevant": "yes" if g.get("relevant") else "no",
                 "title": g.get("title"), "reason": g.get("reason", "")}
                for g in graded
            ])
            st.dataframe(frame, hide_index=True, width="stretch")

        tools = payload.get("tool_results") or {}
        if tools:
            st.markdown("**Tool calls**")
            for name, entry in tools.items():
                st.markdown(f"`{name}`")
                st.code(json.dumps(entry, indent=2, default=str), language="json")

        retrieved = payload.get("retrieved") or []
        if retrieved:
            st.markdown("**Retrieved passages**")
            frame = pd.DataFrame([
                {"#": c.get("idx"), "title": c.get("title"), "date": c.get("date"),
                 "distance": round(float(c.get("distance", 0.0)), 4)}
                for c in retrieved
            ])
            st.dataframe(frame, hide_index=True, width="stretch")
            for chunk in retrieved:
                with st.expander(f"[{chunk.get('idx')}] {chunk.get('title')}"):
                    st.caption(f"{chunk.get('source')} | dated {chunk.get('date')}")
                    st.write(str(chunk.get("text", ""))[:1800])

        sources = payload.get("sources") or []
        if sources:
            st.markdown("**Cited sources**")
            st.dataframe(pd.DataFrame(sources), hide_index=True, width="stretch")


def append_exchange(question: str, version: str) -> None:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.spinner(f"{version} is thinking..."):
        payload = run_query(version, question)
    st.session_state.messages.append({
        "role": "assistant",
        "content": payload.get("answer", ""),
        "payload": payload,
        "version": version,
    })


# --------------------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------------------
status = model_status()
with st.sidebar:
    st.title("ðŸŽ“ AskAgent")
    st.caption("FAST-NUCES Lahore campus assistant Â· Agentic RAG")
    version = st.radio("System version", ["V3", "V2", "V1"], index=0,
                       help="V3 = AskAgent + Corrective RAG, V2 = AskAgent, V1 = raw LLM baseline")
    st.divider()
    st.markdown("**Models**")
    st.write(f"Main: `{status['resolved_main']}`")
    st.write(f"Answer: `{status.get('resolved_answer', status['resolved_main'])}`")
    st.write(f"Fast CRAG grader: `{status['resolved_fast']}`")
    if status["main_fallback"] or status["fast_fallback"]:
        st.warning("The requested Llama models are not exposed by this Groq key; "
                   "the app automatically uses the best available Groq model.")
    st.divider()
    st.markdown("**Try a question**")
    examples = [
        "What CGPA do I need to avoid academic warning in BS?",
        "I have 3 credits A-, 4 credits B+ and 2 credits A. What is my SGPA?",
        "Fall 2026 classes began August 17. Can I get a 100% refund on August 25?",
        "What are the FYP-I eligibility requirements for CS students?",
        "What is the hostel mess menu for next week at the Lahore campus?",
        "What is the weather in Lahore tomorrow?",
    ]
    for example in examples:
        if st.button(example, width="stretch"):
            append_exchange(example, version)
            st.rerun()
    st.divider()
    if st.button("Clear chat", width="stretch"):
        st.session_state.messages = []
        st.rerun()

# --------------------------------------------------------------------------------------
# Chat
# --------------------------------------------------------------------------------------
st.markdown("## Ask about rules, programs, fees, the calendar, GPA or deadlines")
st.caption("Answers cite the university documents as [1], [2], â€¦ Â· Calculations use deterministic Python tools.")

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant":
            payload = message.get("payload") or {}
            if message.get("version"):
                st.caption(f"Version: {message['version']}")
            render_trace(payload)

question = st.chat_input("Ask a FAST-NUCES questionâ€¦")
if question:
    append_exchange(question, version)
    st.rerun()

