"""LangGraph builders for the baseline and memory-enabled agents."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langchain_openai import ChatOpenAI
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.runtime import Runtime
from app.memory import (
    EpisodicMemoryBackend,
    ProfileMemoryBackend,
    SemanticMemoryBackend,
    ShortTermMemoryBackend,
    build_summary,
    extract_episodic_memory,
    extract_profile_memories,
    extract_semantic_memories,
    format_memory_section,
    should_write_memory,
)
from app.prompts import (
    BASE_SYSTEM_PROMPT,
    EPISODIC_EMPTY,
    MEMORY_SYSTEM_PROMPT,
    PROFILE_EMPTY,
    SEMANTIC_EMPTY,
    SUMMARY_EMPTY,
)


class AgentState(MessagesState):
    summary: str
    user_profile: list[dict[str, Any]]
    episodes: list[dict[str, Any]]
    semantic_hits: list[dict[str, Any]]
    retrieved_memory_keys: dict[str, list[str]]
    trajectory_tools: list[str]


@dataclass
class AgentContext:
    user_id: str
    enable_memory: bool
    profile_backend: ProfileMemoryBackend | None = None
    episodic_backend: EpisodicMemoryBackend | None = None
    semantic_backend: SemanticMemoryBackend | None = None


def normalize_base_url(base_url: str | None) -> str | None:
    if not base_url:
        return None
    clean = base_url.rstrip("/")
    if clean.endswith("/v1"):
        return clean
    return f"{clean}/v1"


def create_model(model_name: str, temperature: float = 0.0) -> ChatOpenAI:
    base_url = normalize_base_url(os.getenv("OPENAI_BASE_URL") or os.getenv("LMSTUDIO_BASE_URL"))
    api_key = os.getenv("OPENAI_API_KEY")

    model_kwargs: dict[str, Any] = {
        "model": model_name,
        "temperature": temperature,
    }
    if base_url:
        model_kwargs["base_url"] = base_url.rstrip("/")
        # LM Studio exposes an OpenAI-compatible API and commonly ignores the API key,
        # but the client library still expects one to be present.
        model_kwargs["api_key"] = api_key or "lm-studio"
        
    elif api_key:
        model_kwargs["api_key"] = api_key
    return ChatOpenAI(**model_kwargs)


def _recent_messages(messages: list[BaseMessage], keep_last_messages: int = 6) -> list[BaseMessage]:
    return messages[-keep_last_messages:]


def prepare_context(state: AgentState, runtime: Runtime[AgentContext]) -> dict[str, Any]:
    if not runtime.context.enable_memory:
        return {"summary": "", "user_profile": [], "episodes": [], "semantic_hits": [], "retrieved_memory_keys": {}}

    last_user_message = str(state["messages"][-1].content)
    summary = build_summary(state["messages"])
    profile_memories = runtime.context.profile_backend.query(runtime.context.user_id, last_user_message) if runtime.context.profile_backend else []
    episodic_memories = runtime.context.episodic_backend.query(runtime.context.user_id, last_user_message) if runtime.context.episodic_backend else []
    semantic_memories = runtime.context.semantic_backend.query(runtime.context.user_id, last_user_message) if runtime.context.semantic_backend else []
    return {
        "summary": summary,
        "user_profile": profile_memories,
        "episodes": episodic_memories,
        "semantic_hits": semantic_memories,
        "retrieved_memory_keys": {
            "profile": [memory["key"] for memory in profile_memories],
            "episodic": [memory["key"] for memory in episodic_memories],
            "semantic": [memory["key"] for memory in semantic_memories],
        },
    }


def call_model_factory(model: ChatOpenAI):
    def call_model(state: AgentState, runtime: Runtime[AgentContext], config: RunnableConfig) -> dict[str, Any]:
        tags = ["lab2", "memory-agent" if runtime.context.enable_memory else "baseline-agent"]
        model_input: list[BaseMessage] = []

        if runtime.context.enable_memory:
            summary_block = state.get("summary") or SUMMARY_EMPTY
            profile_block = format_memory_section(state.get("user_profile", [])) or PROFILE_EMPTY
            episodic_block = format_memory_section(state.get("episodes", [])) or EPISODIC_EMPTY
            semantic_block = format_memory_section(state.get("semantic_hits", [])) or SEMANTIC_EMPTY
            system_prompt = MEMORY_SYSTEM_PROMPT.format(
                summary_block=summary_block,
                profile_block=profile_block,
                episodic_block=episodic_block,
                semantic_block=semantic_block,
            )
        else:
            system_prompt = BASE_SYSTEM_PROMPT

        model_input.append(SystemMessage(content=system_prompt))
        model_input.extend(_recent_messages(state["messages"]))
        response = model.with_config({"tags": tags, "metadata": {"thread_id": config["configurable"]["thread_id"]}}).invoke(model_input)

        tool_calls = [call["name"] for call in getattr(response, "tool_calls", [])]
        return {"messages": [response], "trajectory_tools": tool_calls}

    return call_model


def write_memory(state: AgentState, runtime: Runtime[AgentContext], config: RunnableConfig) -> dict[str, Any]:
    if not runtime.context.enable_memory:
        return {}

    thread_id = config["configurable"]["thread_id"]
    last_user = next((message for message in reversed(state["messages"]) if message.type == "human"), None)
    last_ai = next((message for message in reversed(state["messages"]) if message.type == "ai"), None)
    if last_user is None or last_ai is None:
        return {}
    if not should_write_memory(str(last_user.content)):
        return {}

    profile_records = extract_profile_memories(str(last_user.content))
    if runtime.context.profile_backend is not None:
        runtime.context.profile_backend.upsert(runtime.context.user_id, profile_records)

    semantic_records = extract_semantic_memories(str(last_user.content), profile_records)
    if runtime.context.semantic_backend is not None:
        runtime.context.semantic_backend.upsert(runtime.context.user_id, semantic_records)

    episodic_record = extract_episodic_memory(str(last_user.content), str(last_ai.content), thread_id)
    if runtime.context.episodic_backend is not None:
        runtime.context.episodic_backend.append(runtime.context.user_id, episodic_record)
    return {}


def build_agent_graph(
    *,
    model_name: str,
    enable_memory: bool,
    short_term_backend: ShortTermMemoryBackend,
) -> tuple[Any, ShortTermMemoryBackend]:
    model = create_model(model_name)
    builder = StateGraph(AgentState, context_schema=AgentContext)

    if enable_memory:
        builder.add_node("prepare_context", prepare_context)
        builder.add_node("call_model", call_model_factory(model))
        builder.add_node("write_memory", write_memory)
        builder.add_edge(START, "prepare_context")
        builder.add_edge("prepare_context", "call_model")
        builder.add_edge("call_model", "write_memory")
        graph = builder.compile(checkpointer=short_term_backend.checkpointer)
    else:
        builder.add_node("call_model", call_model_factory(model))
        builder.add_edge(START, "call_model")
        graph = builder.compile(checkpointer=short_term_backend.checkpointer)

    return graph, short_term_backend


def build_input(user_message: str) -> dict[str, Any]:
    return {
        "messages": [HumanMessage(content=user_message)],
        "summary": "",
        "user_profile": [],
        "episodes": [],
        "semantic_hits": [],
        "retrieved_memory_keys": {},
        "trajectory_tools": [],
    }
