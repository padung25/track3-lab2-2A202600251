"""High-level agent wrapper used by the benchmark harness."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Any

from langchain_core.messages import AIMessage

from app.graph import AgentContext, build_agent_graph, build_input
from app.memory import EpisodicMemoryBackend, ProfileMemoryBackend, SemanticMemoryBackend, ShortTermMemoryBackend


@dataclass
class AgentTurnResult:
    response_text: str
    latency_seconds: float
    usage: dict[str, int]
    retrieved_memory_keys: dict[str, list[str]]
    retrieved_memories: dict[str, list[dict[str, Any]]]
    trajectory_tools: list[str]


class LabAgent:
    def __init__(self, *, mode: str, model_name: str | None = None) -> None:
        self.mode = mode
        self.enable_memory = mode == "memory"
        self.model_name = model_name or os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
        self.short_term_backend = ShortTermMemoryBackend()
        self.profile_backend = ProfileMemoryBackend() if self.enable_memory else None
        self.episodic_backend = EpisodicMemoryBackend() if self.enable_memory else None
        self.semantic_backend = SemanticMemoryBackend() if self.enable_memory else None
        self.graph, self.checkpointer = build_agent_graph(
            model_name=self.model_name,
            enable_memory=self.enable_memory,
            short_term_backend=self.short_term_backend,
        )

    def invoke(self, *, user_message: str, thread_id: str, user_id: str) -> AgentTurnResult:
        start = time.perf_counter()
        result = self.graph.invoke(
            build_input(user_message),
            {"configurable": {"thread_id": thread_id}},
            context=AgentContext(
                user_id=user_id,
                enable_memory=self.enable_memory,
                profile_backend=self.profile_backend,
                episodic_backend=self.episodic_backend,
                semantic_backend=self.semantic_backend,
            ),
        )
        latency_seconds = time.perf_counter() - start

        ai_message = next(
            (message for message in reversed(result["messages"]) if isinstance(message, AIMessage)),
            None,
        )
        if ai_message is None:
            raise RuntimeError("Agent did not return an AIMessage.")

        usage = {
            "input_tokens": int(ai_message.usage_metadata.get("input_tokens", 0)),
            "output_tokens": int(ai_message.usage_metadata.get("output_tokens", 0)),
            "total_tokens": int(ai_message.usage_metadata.get("total_tokens", 0)),
        }
        return AgentTurnResult(
            response_text=str(ai_message.content),
            latency_seconds=latency_seconds,
            usage=usage,
            retrieved_memory_keys=result.get("retrieved_memory_keys", {}),
            retrieved_memories={
                "profile": result.get("user_profile", []),
                "episodic": result.get("episodes", []),
                "semantic": result.get("semantic_hits", []),
            },
            trajectory_tools=result.get("trajectory_tools", []),
        )
