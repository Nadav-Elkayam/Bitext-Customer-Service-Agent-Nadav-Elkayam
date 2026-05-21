"""
Streamlit web UI for the Bitext Data Analyst LangGraph agent.

Wraps the compiled graph from main.py without altering CLI or MCP entry points.
"""

from __future__ import annotations

import json
from typing import Any

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from main import (
    CHECKPOINT_DB,
    AgentState,
    _profile_path,
    graph,
    load_bitext_dataset,
    load_user_profile,
    reset_filter_context,
)

OBSERVATION_PREVIEW_LEN = 500
EXPANDER_LABEL = "🔍 Agent Reasoning Step"


@st.cache_resource
def _ensure_dataset_loaded() -> str:
    load_bitext_dataset()
    return "ready"


def _truncate(text: str, limit: int = OBSERVATION_PREVIEW_LEN) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + "..."


def format_ui_reasoning_step(node_name: str, update: dict[str, Any]) -> list[str]:
    """Return reasoning expander lines; text-only AIMessages are excluded (main bubble)."""
    step_logs: list[str] = []

    if node_name == "router" and update.get("query_type"):
        step_logs.append(f"[router] classification: {update['query_type']}")

    elif node_name == "agent":
        if "messages" in update:
            for m in update["messages"]:
                if isinstance(m, AIMessage):
                    if m.tool_calls:
                        for tc in m.tool_calls:
                            args_str = json.dumps(tc.get("args", {}), ensure_ascii=False)
                            step_logs.append(
                                f"[agent tool dispatch] Activating tool: {tc['name']}({args_str})"
                            )

    elif node_name == "tools":
        for m in update.get("messages", []):
            if isinstance(m, ToolMessage):
                preview = _truncate(str(m.content))
                name = m.name or "unknown"
                step_logs.append(f"[tools] observation ({name}): {preview}")

    elif node_name == "profile_updater":
        step_logs.append(f"[{node_name}] profile updated for this session")

    if not step_logs and node_name != "agent":
        step_logs.append(f"[graph] -> {node_name}")

    return step_logs


def _init_session_state() -> None:
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "session_id" not in st.session_state:
        st.session_state.session_id = "default_session"
    if "_tracked_session_id" not in st.session_state:
        st.session_state._tracked_session_id = st.session_state.session_id


def _handle_session_change(session_id: str) -> None:
    if session_id != st.session_state._tracked_session_id:
        st.session_state.messages = []
        st.session_state._tracked_session_id = session_id
    st.session_state.session_id = session_id


def _render_reasoning_steps(steps: list[str]) -> None:
    for i, step_text in enumerate(steps, start=1):
        with st.expander(f"{EXPANDER_LABEL} {i}", expanded=False):
            st.code(step_text, language=None)


def _render_chat_history() -> None:
    for turn in st.session_state.messages:
        role = turn["role"]
        with st.chat_message(role):
            steps = turn.get("steps")
            if role == "assistant" and steps:
                _render_reasoning_steps(steps)
            st.markdown(turn["content"])


def _render_sidebar_status(session_id: str) -> None:
    profile = load_user_profile(session_id)
    profile_file = _profile_path(session_id)

    st.sidebar.markdown("**Persistence**")
    st.sidebar.info(
        f"**Active thread:** `{session_id}`\n\n"
        f"**SqliteSaver:** `{CHECKPOINT_DB}`\n\n"
        f"**User profile:** `{profile_file}`"
    )
    st.sidebar.caption(
        "Checkpoints and profiles are keyed by Session ID. "
        "Changing the ID clears the chat UI; LangGraph restores history on the next query."
    )
    with st.sidebar.expander("Current user profile", expanded=False):
        st.json(profile)
        if profile.get("name") == "Unknown" and not profile.get("preferences"):
            st.caption("Profile will populate as you chat in this session.")


def _run_agent_turn(prompt: str, session_id: str) -> tuple[str, list[str]]:
    reset_filter_context()
    config: dict[str, Any] = {"configurable": {"thread_id": session_id}}
    inputs: AgentState = {
        "messages": [HumanMessage(content=prompt)],
        "iterations": 0,
    }

    reasoning_steps: list[str] = []
    step_index = 0

    for chunk in graph.stream(inputs, config=config, stream_mode="updates"):
        for node_name, update in chunk.items():
            for line in format_ui_reasoning_step(node_name, update):
                reasoning_steps.append(line)
                step_index += 1
                with st.expander(f"{EXPANDER_LABEL} {step_index}", expanded=False):
                    st.code(line, language=None)

    snapshot = graph.get_state(config)
    final_answer = ""
    if snapshot.values and "messages" in snapshot.values:
        for m in reversed(snapshot.values["messages"]):
            if isinstance(m, AIMessage) and not m.tool_calls:
                final_answer = m.content
                break

    if not final_answer:
        final_answer = "I could not produce an answer for that question."

    return final_answer, reasoning_steps


def main() -> None:
    st.set_page_config(
        page_title="Bitext Data Analyst",
        page_icon="📊",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    _init_session_state()
    _ensure_dataset_loaded()

    st.sidebar.header("Session")
    session_id = st.sidebar.text_input(
        "Session ID (Thread ID)",
        value=st.session_state.session_id,
        key="session_id_input",
        help="LangGraph thread_id for checkpoints.db and profile JSON.",
    )
    _handle_session_change(session_id.strip() or "default_session")
    _render_sidebar_status(st.session_state.session_id)

    st.title("Bitext Customer Service Data Analyst")
    st.caption(
        "Ask questions about categories, intents, utterances, and agent responses. "
        "Reasoning steps appear in expanders below each answer."
    )

    _render_chat_history()

    prompt = st.chat_input("Ask about the Bitext customer support dataset...")
    if not prompt:
        return

    st.session_state.messages.append({"role": "user", "content": prompt, "steps": None})

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        try:
            final_answer, reasoning_steps = _run_agent_turn(
                prompt, st.session_state.session_id
            )
            st.markdown(final_answer)
        except ValueError as exc:
            final_answer = f"Configuration error: {exc}"
            reasoning_steps = []
            st.error(final_answer)
        except Exception as exc:
            final_answer = f"Something went wrong: {exc}"
            reasoning_steps = []
            st.error(final_answer)

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": final_answer,
            "steps": reasoning_steps,
        }
    )
    st.rerun()


if __name__ == "__main__":
    main()
