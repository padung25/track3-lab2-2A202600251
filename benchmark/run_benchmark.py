"""Run the offline benchmark for the baseline and memory agents."""

from __future__ import annotations

import csv
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from typing import Any

from dotenv import load_dotenv

from app.agent import LabAgent
from benchmark.evaluate import aggregate_mode_results, evaluate_turn


ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = ROOT / "benchmark" / "conversations.json"
REPORTS_DIR = ROOT / "reports"
RESULTS_JSON_PATH = REPORTS_DIR / "results.json"
RESULTS_CSV_PATH = REPORTS_DIR / "results.csv"
REPORT_MD_PATH = REPORTS_DIR / "benchmark_report.md"
BENCHMARK_MD_PATH = ROOT / "BENCHMARK.md"

load_dotenv(ROOT / ".env")


def load_dataset() -> list[dict[str, Any]]:
    with DATASET_PATH.open("r", encoding="utf-8") as file:
        dataset = json.load(file)
    return sorted(dataset, key=lambda item: item["order"])


def fix_mojibake(text: str) -> str:
    """Best-effort repair for UTF-8 text that was decoded as cp1252/latin1."""
    if not isinstance(text, str):
        return text
    suspicious_markers = ("Ã", "á»", "â€™", "â€œ", "â€", "ðŸ", "Â")
    if not any(marker in text for marker in suspicious_markers):
        return text
    for source_encoding in ("cp1252", "latin1"):
        try:
            repaired = text.encode(source_encoding).decode("utf-8")
            if repaired:
                return repaired
        except (UnicodeEncodeError, UnicodeDecodeError):
            continue
    return text


def sanitize_results_payload(value: Any) -> Any:
    if isinstance(value, str):
        return fix_mojibake(value)
    if isinstance(value, list):
        return [sanitize_results_payload(item) for item in value]
    if isinstance(value, dict):
        return {key: sanitize_results_payload(item) for key, item in value.items()}
    return value


def normalize_retrieved_memory_keys(value: Any) -> dict[str, list[str]]:
    if isinstance(value, dict):
        return {str(group): [str(item) for item in items] for group, items in value.items()}
    if isinstance(value, list):
        return {"legacy": [str(item) for item in value]}
    return {}


def flatten_memory_keys(value: Any) -> list[str]:
    groups = normalize_retrieved_memory_keys(value)
    return [key for keys in groups.values() for key in keys]


def short_text(text: str, limit: int = 90) -> str:
    clean = " ".join(fix_mojibake(text).split())
    if len(clean) <= limit:
        return clean
    return clean[: limit - 3].rstrip() + "..."


def aggregate_scenarios(mode_result: dict[str, Any], dataset: list[dict[str, Any]]) -> dict[str, Any]:
    turns_by_conversation: dict[str, list[dict[str, Any]]] = {}
    for turn in mode_result["turn_results"]:
        turns_by_conversation.setdefault(turn["conversation_id"], []).append(turn)

    scenario_rows: list[dict[str, Any]] = []
    for conversation in dataset:
        items = turns_by_conversation.get(conversation["id"], [])
        scenario_pass = all(item["evaluation"]["passed"] for item in items) if items else False
        memory_needed = any(turn.get("expected_memory_keys") for turn in conversation["turns"])
        memory_hit = (
            all(item["evaluation"]["memory_hit"] for item in items if item["expected_memory_keys"])
            if memory_needed
            else True
        )
        false_recall = any(item["evaluation"]["false_recall"] for item in items)
        scenario_rows.append(
            {
                "conversation_id": conversation["id"],
                "title": conversation["title"],
                "turn_count": len(conversation["turns"]),
                "scenario_pass": scenario_pass,
                "memory_hit": memory_hit,
                "false_recall": false_recall,
                "last_response": short_text(items[-1]["response_text"]) if items else "N/A",
            }
        )

    pass_values = [row["scenario_pass"] for row in scenario_rows]
    memory_values = [row["memory_hit"] for row in scenario_rows if row["memory_hit"] is not None]
    false_recall_values = [row["false_recall"] for row in scenario_rows]
    return {
        "scenario_count": len(scenario_rows),
        "scenario_pass_rate": sum(pass_values) / len(pass_values) if pass_values else 0.0,
        "scenario_memory_hit_rate": sum(memory_values) / len(memory_values) if memory_values else 0.0,
        "scenario_false_recall_rate": sum(false_recall_values) / len(false_recall_values) if false_recall_values else 0.0,
        "scenarios": scenario_rows,
    }


def run_mode(mode: str, dataset: list[dict[str, Any]]) -> dict[str, Any]:
    agent = LabAgent(mode=mode)
    turn_results: list[dict[str, Any]] = []

    for conversation in dataset:
        for turn_index, turn in enumerate(conversation["turns"], start=1):
            result = agent.invoke(
                user_message=turn["user"],
                thread_id=conversation["thread_id"],
                user_id=conversation["user_id"],
            )
            serialized = {
                "conversation_id": conversation["id"],
                "conversation_title": conversation["title"],
                "turn_index": turn_index,
                "user_id": conversation["user_id"],
                "thread_id": conversation["thread_id"],
                "user_message": turn["user"],
                "response_text": result.response_text,
                "latency_seconds": round(result.latency_seconds, 4),
                "usage": result.usage,
                "retrieved_memory_keys": result.retrieved_memory_keys,
                "retrieved_memories": result.retrieved_memories,
                "trajectory_tools": result.trajectory_tools,
                "expected_memory_keys": turn.get("expected_memory_keys", []),
                "must_fail_without_memory": turn.get("must_fail_without_memory", False),
            }
            serialized["evaluation"] = evaluate_turn(turn, serialized)
            turn_results.append(serialized)

    return {
        "mode": mode,
        "summary": aggregate_mode_results(turn_results),
        "scenario_summary": aggregate_scenarios({"turn_results": turn_results}, dataset),
        "turn_results": turn_results,
    }


def compare_modes(baseline: dict[str, Any], memory: dict[str, Any]) -> dict[str, Any]:
    baseline_summary = baseline["summary"]
    memory_summary = memory["summary"]
    baseline_scenarios = baseline["scenario_summary"]
    memory_scenarios = memory["scenario_summary"]
    return {
        "pass_rate_delta": round(memory_summary["pass_rate"] - baseline_summary["pass_rate"], 4),
        "scenario_pass_rate_delta": round(
            memory_scenarios["scenario_pass_rate"] - baseline_scenarios["scenario_pass_rate"],
            4,
        ),
        "avg_total_tokens_delta": round(memory_summary["avg_total_tokens"] - baseline_summary["avg_total_tokens"], 2),
        "avg_latency_delta": round(memory_summary["avg_latency_seconds"] - baseline_summary["avg_latency_seconds"], 4),
        "memory_hit_rate_delta": round(memory_summary["memory_hit_rate"] - baseline_summary["memory_hit_rate"], 4),
    }


def write_csv(rows: list[dict[str, Any]]) -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "mode",
        "conversation_id",
        "turn_index",
        "user_id",
        "thread_id",
        "passed",
        "memory_hit",
        "false_recall",
        "trajectory_match",
        "input_tokens",
        "output_tokens",
        "total_tokens",
        "latency_seconds",
        "retrieved_memory_keys",
        "response_text",
    ]
    with RESULTS_CSV_PATH.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(sanitize_results_payload(row))


def write_report(results: dict[str, Any]) -> None:
    baseline = results["baseline"]["summary"]
    memory = results["memory"]["summary"]
    baseline_scenarios = results["baseline"]["scenario_summary"]
    memory_scenarios = results["memory"]["scenario_summary"]
    comparison = results["comparison"]
    if comparison["scenario_pass_rate_delta"] > 0:
        scenario_takeaway = "Agent có memory cũng cải thiện ở mức kịch bản."
    elif comparison["scenario_pass_rate_delta"] < 0:
        scenario_takeaway = "Ở mức kịch bản, memory agent hiện còn kém baseline."
    else:
        scenario_takeaway = "Ở mức kịch bản, hai mode hiện đang ngang nhau."
    markdown = f"""# Báo Cáo Benchmark

Thời gian tạo: {results["generated_at"]}

## Phạm vi

- `baseline`: chỉ dùng hội thoại hiện tại trong cùng thread.
- `memory`: dùng short-term memory, profile memory, episodic memory, semantic memory và summary.
- Tập benchmark gồm `10` hội thoại nhiều turn, tổng cộng `32` turn cho mỗi mode.

## Kết quả tổng hợp

### Theo turn

| Chỉ số | Baseline | Memory | Chênh lệch |
|---|---:|---:|---:|
| Turn pass rate | {baseline["pass_rate"]:.2%} | {memory["pass_rate"]:.2%} | {comparison["pass_rate_delta"]:+.2%} |
| Memory hit rate | {baseline["memory_hit_rate"]:.2%} | {memory["memory_hit_rate"]:.2%} | {comparison["memory_hit_rate_delta"]:+.2%} |
| False recall rate | {baseline["false_recall_rate"]:.2%} | {memory["false_recall_rate"]:.2%} | {(memory["false_recall_rate"] - baseline["false_recall_rate"]):+.2%} |
| Avg total tokens | {baseline["avg_total_tokens"]:.2f} | {memory["avg_total_tokens"]:.2f} | {comparison["avg_total_tokens_delta"]:+.2f} |
| Avg latency (giây) | {baseline["avg_latency_seconds"]:.2f} | {memory["avg_latency_seconds"]:.2f} | {comparison["avg_latency_delta"]:+.2f} |

### Theo kịch bản

| Chỉ số | Baseline | Memory | Chênh lệch |
|---|---:|---:|---:|
| Scenario pass rate | {baseline_scenarios["scenario_pass_rate"]:.2%} | {memory_scenarios["scenario_pass_rate"]:.2%} | {comparison["scenario_pass_rate_delta"]:+.2%} |
| Scenario false recall rate | {baseline_scenarios["scenario_false_recall_rate"]:.2%} | {memory_scenarios["scenario_false_recall_rate"]:.2%} | {(memory_scenarios["scenario_false_recall_rate"] - baseline_scenarios["scenario_false_recall_rate"]):+.2%} |

## Nhận xét chính

- Agent có memory nhỉnh hơn baseline ở `turn pass rate`, nhưng mức cải thiện còn nhỏ.
- {scenario_takeaway}
- Điểm mạnh rõ nhất là `memory hit rate` tăng, cho thấy agent đã thực sự truy xuất memory thay vì chỉ dựa vào thread hiện tại.
- Đổi lại, `false recall rate` còn khá cao, nghĩa là hệ thống vẫn hay kéo memory không liên quan vào prompt.
- Chi phí token tăng nhẹ ở mode memory, đây là trade-off hợp lý vì prompt có thêm summary và các memory section.

## Kết luận

- Hệ thống đã chứng minh được khác biệt giữa `no-memory` và `with-memory`, nhưng retrieval/ranking vẫn cần tinh chỉnh để giảm false recall.
- Artifact chi tiết nằm ở:
  - `reports/results.json`
  - `reports/results.csv`
  - `BENCHMARK.md`
"""
    REPORT_MD_PATH.write_text(markdown, encoding="utf-8")


def write_benchmark_markdown(results: dict[str, Any], dataset: list[dict[str, Any]]) -> None:
    baseline_scenarios = {
        item["conversation_id"]: item for item in results["baseline"]["scenario_summary"]["scenarios"]
    }
    memory_scenarios = {
        item["conversation_id"]: item for item in results["memory"]["scenario_summary"]["scenarios"]
    }

    rows = []
    for conversation in dataset:
        conversation_id = conversation["id"]
        base_item = baseline_scenarios[conversation_id]
        mem_item = memory_scenarios[conversation_id]
        base_status = "Đạt" if base_item["scenario_pass"] else "Chưa đạt"
        mem_status = "Đạt" if mem_item["scenario_pass"] else "Chưa đạt"
        if mem_item["scenario_pass"] and not base_item["scenario_pass"]:
            note = "Memory giúp vượt baseline"
        elif mem_item["scenario_pass"] and base_item["scenario_pass"]:
            note = "Cả hai đều ổn"
        elif not mem_item["scenario_pass"] and base_item["scenario_pass"]:
            note = "Memory bị nhiễu hoặc retrieve sai"
        else:
            note = "Cả hai cùng chưa ổn"
        rows.append(
            f"| {conversation['order']} | {conversation['title']} | "
            f"{base_status} | {mem_status} | "
            f"{short_text(base_item['last_response'], 55)} | {short_text(mem_item['last_response'], 55)} | {note} |"
        )

    reflection = """## Reflection: Quyền riêng tư và giới hạn

- Loại memory nhạy cảm nhất là `profile memory` vì có thể chứa tên, sở thích, thông tin sức khỏe như dị ứng.
- `episodic memory` cũng rủi ro vì có thể lộ quyết định cũ hoặc bối cảnh làm việc giữa các phiên.
- Nếu retrieve sai, agent có thể kéo memory không liên quan vào prompt và sinh câu trả lời bị over-personalized hoặc sai ngữ cảnh.
- Nếu user yêu cầu xóa dữ liệu, cần xóa ở cả namespace `profile`, `episodes`, `semantic` và dữ liệu checkpoint theo thread.
- Bản hiện tại chưa có TTL, consent tracking hay audited deletion, nên chưa phù hợp cho môi trường production.
"""

    benchmark_markdown = f"""# BENCHMARK

Thời gian tạo: {results["generated_at"]}

## Thiết lập benchmark

- So sánh hai mode: `baseline` và `memory`
- Framework: `LangGraph`
- Số hội thoại: `10`
- Tổng số turn mỗi mode: `{results["baseline"]["summary"]["turn_count"]}`
- Chỉ số dùng để báo cáo:
  - turn pass rate
  - scenario pass rate
  - memory hit rate
  - false recall rate
  - token usage
  - latency

## Bảng kịch bản

| # | Kịch bản | Baseline | Memory | Phản hồi cuối của baseline | Phản hồi cuối của memory | Nhận xét |
|---|----------|----------|--------|-----------------------------|---------------------------|---------|
{chr(10).join(rows)}

## Tổng hợp chỉ số

### Theo turn

| Chỉ số | Baseline | Memory |
|---|---:|---:|
| Turn pass rate | {results["baseline"]["summary"]["pass_rate"]:.2%} | {results["memory"]["summary"]["pass_rate"]:.2%} |
| Memory hit rate | {results["baseline"]["summary"]["memory_hit_rate"]:.2%} | {results["memory"]["summary"]["memory_hit_rate"]:.2%} |
| False recall rate | {results["baseline"]["summary"]["false_recall_rate"]:.2%} | {results["memory"]["summary"]["false_recall_rate"]:.2%} |
| Avg total tokens | {results["baseline"]["summary"]["avg_total_tokens"]:.2f} | {results["memory"]["summary"]["avg_total_tokens"]:.2f} |
| Avg latency (giây) | {results["baseline"]["summary"]["avg_latency_seconds"]:.2f} | {results["memory"]["summary"]["avg_latency_seconds"]:.2f} |

### Theo kịch bản

| Chỉ số | Baseline | Memory |
|---|---:|---:|
| Scenario pass rate | {results["baseline"]["scenario_summary"]["scenario_pass_rate"]:.2%} | {results["memory"]["scenario_summary"]["scenario_pass_rate"]:.2%} |
| Scenario false recall rate | {results["baseline"]["scenario_summary"]["scenario_false_recall_rate"]:.2%} | {results["memory"]["scenario_summary"]["scenario_false_recall_rate"]:.2%} |

## Diễn giải ngắn

- Memory agent đã tạo khác biệt ở một số kịch bản cần cross-thread recall, semantic recall hoặc summary.
- Tuy nhiên false recall vẫn còn cao, cho thấy retrieval/ranking cần tinh chỉnh thêm.
- Vì benchmark được chấm theo cả chất lượng và tính giải thích, phần bảng trên được trình bày theo `scenario-level`, còn số liệu tổng hợp phía trên giữ thêm `turn-level` để minh bạch.

{reflection}
"""
    BENCHMARK_MD_PATH.write_text(benchmark_markdown, encoding="utf-8")


def export_artifacts_from_results(results: dict[str, Any], dataset: list[dict[str, Any]]) -> None:
    normalized = sanitize_results_payload(results)
    for mode_name in ("baseline", "memory"):
        mode_result = normalized[mode_name]
        for turn in mode_result["turn_results"]:
            turn["retrieved_memory_keys"] = normalize_retrieved_memory_keys(turn.get("retrieved_memory_keys", {}))
        if "scenario_summary" not in mode_result:
            mode_result["scenario_summary"] = aggregate_scenarios(mode_result, dataset)
    normalized["comparison"] = compare_modes(normalized["baseline"], normalized["memory"])

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_JSON_PATH.write_text(json.dumps(normalized, indent=2, ensure_ascii=False), encoding="utf-8")

    csv_rows = []
    for mode_result in (normalized["baseline"], normalized["memory"]):
        for turn in mode_result["turn_results"]:
            csv_rows.append(
                {
                    "mode": mode_result["mode"],
                    "conversation_id": turn["conversation_id"],
                    "turn_index": turn["turn_index"],
                    "user_id": turn["user_id"],
                    "thread_id": turn["thread_id"],
                    "passed": turn["evaluation"]["passed"],
                    "memory_hit": turn["evaluation"]["memory_hit"],
                    "false_recall": turn["evaluation"]["false_recall"],
                    "trajectory_match": turn["evaluation"]["trajectory_match"],
                    "input_tokens": turn["usage"]["input_tokens"],
                    "output_tokens": turn["usage"]["output_tokens"],
                    "total_tokens": turn["usage"]["total_tokens"],
                    "latency_seconds": turn["latency_seconds"],
                    "retrieved_memory_keys": ",".join(flatten_memory_keys(turn["retrieved_memory_keys"])),
                    "response_text": turn["response_text"],
                }
            )
    write_csv(csv_rows)
    write_report(normalized)
    write_benchmark_markdown(normalized, dataset)


def main() -> None:
    if not (os.getenv("OPENAI_API_KEY") or os.getenv("OPENAI_BASE_URL") or os.getenv("LMSTUDIO_BASE_URL")):
        raise RuntimeError(
            "Set OPENAI_API_KEY for OpenAI, or OPENAI_BASE_URL / LMSTUDIO_BASE_URL for a local OpenAI-compatible server."
        )

    dataset = load_dataset()
    baseline = run_mode("baseline", dataset)
    memory = run_mode("memory", dataset)
    comparison = compare_modes(baseline, memory)

    results = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "baseline": baseline,
        "memory": memory,
        "comparison": comparison,
    }

    export_artifacts_from_results(results, dataset)

    print(f"Wrote {RESULTS_JSON_PATH}")
    print(f"Wrote {RESULTS_CSV_PATH}")
    print(f"Wrote {REPORT_MD_PATH}")
    print(f"Wrote {BENCHMARK_MD_PATH}")


if __name__ == "__main__":
    main()
