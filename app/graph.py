"""LangGraph builders for the baseline and memory-enabled agents."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.runtime import Runtime
from langgraph.store.memory import InMemoryStore
from app.memory import (
    build_summary,
    extract_episodic_memory,
    extract_profile_memories,
    extract_semantic_memories,
    format_memory_section,
    retrieve_episodic_memories,
    retrieve_profile_memories,
    retrieve_semantic_memories,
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
    if not runtime.context.enable_memory or runtime.store is None:
        return {"summary": "", "user_profile": [], "episodes": [], "semantic_hits": [], "retrieved_memory_keys": {}}

    last_user_message = str(state["messages"][-1].content)
    summary = build_summary(state["messages"])
    profile_memories = retrieve_profile_memories(runtime.store, runtime.context.user_id, last_user_message)
    episodic_memories = retrieve_episodic_memories(runtime.store, runtime.context.user_id, last_user_message)
    semantic_memories = retrieve_semantic_memories(runtime.store, runtime.context.user_id, last_user_message)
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
    if not runtime.context.enable_memory or runtime.store is None:
        return {}

    thread_id = config["configurable"]["thread_id"]
    last_user = next((message for message in reversed(state["messages"]) if message.type == "human"), None)
    last_ai = next((message for message in reversed(state["messages"]) if message.type == "ai"), None)
    if last_user is None or last_ai is None:
        return {}
    if not should_write_memory(str(last_user.content)):
        return {}

    profile_records = extract_profile_memories(str(last_user.content))
    for record in profile_records:
        runtime.store.put(
            ("profile", runtime.context.user_id),
            record.key,
            record.value,
            index=["text", "value"],
        )

    semantic_records = extract_semantic_memories(str(last_user.content), profile_records)
    for record in semantic_records:
        runtime.store.put(
            ("semantic", runtime.context.user_id),
            record.key,
            record.value,
            index=["text", "value", "tags"],
        )

    episodic_record = extract_episodic_memory(str(last_user.content), str(last_ai.content), thread_id)
    if episodic_record is not None:
        runtime.store.put(
            ("episodes", runtime.context.user_id),
            episodic_record.key,
            episodic_record.value,
            index=["text", "tags"],
        )
    return {}


def build_agent_graph(
    *,
    model_name: str,
    enable_memory: bool,
    store: InMemoryStore | None = None,
) -> tuple[Any, InMemorySaver]:
    model = create_model(model_name)
    checkpointer = InMemorySaver()
    builder = StateGraph(AgentState, context_schema=AgentContext)

    if enable_memory:
        builder.add_node("prepare_context", prepare_context)
        builder.add_node("call_model", call_model_factory(model))
        builder.add_node("write_memory", write_memory)
        builder.add_edge(START, "prepare_context")
        builder.add_edge("prepare_context", "call_model")
        builder.add_edge("call_model", "write_memory")
        graph = builder.compile(checkpointer=checkpointer, store=store)
    else:
        builder.add_node("call_model", call_model_factory(model))
        builder.add_edge(START, "call_model")
        graph = builder.compile(checkpointer=checkpointer)

    return graph, checkpointer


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
