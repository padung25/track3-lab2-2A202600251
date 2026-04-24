"""Evaluation helpers for the benchmark harness."""

from __future__ import annotations

from statistics import mean
from typing import Any


def contains_keywords(text: str, keywords: list[str]) -> bool:
    lowered = text.lower()
    return all(keyword.lower() in lowered for keyword in keywords)


def contains_forbidden_keywords(text: str, keywords: list[str]) -> bool:
    lowered = text.lower()
    return any(keyword.lower() in lowered for keyword in keywords)


def evaluate_turn(turn_spec: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
    response_text = result["response_text"]
    expect_keywords = turn_spec.get("expect_keywords", [])
    reject_keywords = turn_spec.get("reject_keywords", [])
    expected_memory_keys = set(turn_spec.get("expected_memory_keys", []))
    retrieved_key_groups = result.get("retrieved_memory_keys", {})
    retrieved_memory_keys = {
        key
        for group in retrieved_key_groups.values()
        for key in group
    }
    expected_tools = set(turn_spec.get("expected_tools", []))
    actual_tools = set(result.get("trajectory_tools", []))

    passed = contains_keywords(response_text, expect_keywords) and not contains_forbidden_keywords(
        response_text,
        reject_keywords,
    )
    memory_hit = not expected_memory_keys or expected_memory_keys.issubset(retrieved_memory_keys)
    false_recall = bool(retrieved_memory_keys) and not expected_memory_keys.intersection(retrieved_memory_keys)

    if expected_tools:
        trajectory_match = expected_tools == actual_tools
    else:
        trajectory_match = actual_tools == set()

    return {
        "passed": passed,
        "memory_hit": memory_hit,
        "false_recall": false_recall,
        "trajectory_match": trajectory_match,
    }


def aggregate_mode_results(turn_results: list[dict[str, Any]]) -> dict[str, Any]:
    passed = [item["evaluation"]["passed"] for item in turn_results]
    memory_hits = [item["evaluation"]["memory_hit"] for item in turn_results if item["expected_memory_keys"]]
    false_recalls = [item["evaluation"]["false_recall"] for item in turn_results]
    trajectory_matches = [item["evaluation"]["trajectory_match"] for item in turn_results]

    input_tokens = [item["usage"]["input_tokens"] for item in turn_results]
    output_tokens = [item["usage"]["output_tokens"] for item in turn_results]
    total_tokens = [item["usage"]["total_tokens"] for item in turn_results]
    latencies = [item["latency_seconds"] for item in turn_results]

    return {
        "turn_count": len(turn_results),
        "pass_rate": sum(passed) / len(passed) if passed else 0.0,
        "memory_hit_rate": sum(memory_hits) / len(memory_hits) if memory_hits else 1.0,
        "false_recall_rate": sum(false_recalls) / len(false_recalls) if false_recalls else 0.0,
        "trajectory_match_rate": sum(trajectory_matches) / len(trajectory_matches) if trajectory_matches else 1.0,
        "avg_input_tokens": mean(input_tokens) if input_tokens else 0.0,
        "avg_output_tokens": mean(output_tokens) if output_tokens else 0.0,
        "avg_total_tokens": mean(total_tokens) if total_tokens else 0.0,
        "avg_latency_seconds": mean(latencies) if latencies else 0.0,
    }
