# Báo Cáo Benchmark

Thời gian tạo: 2026-04-24T07:08:32.611058+00:00

## Phạm vi

- `baseline`: chỉ dùng hội thoại hiện tại trong cùng thread.
- `memory`: dùng short-term memory, profile memory, episodic memory, semantic memory và summary.
- Tập benchmark gồm `10` hội thoại nhiều turn, tổng cộng `32` turn cho mỗi mode.

## Kết quả tổng hợp

### Theo turn

| Chỉ số | Baseline | Memory | Chênh lệch |
|---|---:|---:|---:|
| Turn pass rate | 53.12% | 65.62% | +12.50% |
| Memory hit rate | 0.00% | 25.00% | +25.00% |
| False recall rate | 0.00% | 25.00% | +25.00% |
| Avg total tokens | 1357.78 | 1369.12 | +11.34 |
| Avg latency (giây) | 7.58 | 8.31 | +0.73 |

### Theo kịch bản

| Chỉ số | Baseline | Memory | Chênh lệch |
|---|---:|---:|---:|
| Scenario pass rate | 20.00% | 40.00% | +20.00% |
| Scenario false recall rate | 0.00% | 70.00% | +70.00% |

## Nhận xét chính

- Agent có memory nhỉnh hơn baseline ở `turn pass rate`, nhưng mức cải thiện còn nhỏ.
- Agent có memory cũng cải thiện ở mức kịch bản.
- Điểm mạnh rõ nhất là `memory hit rate` tăng, cho thấy agent đã thực sự truy xuất memory thay vì chỉ dựa vào thread hiện tại.
- Đổi lại, `false recall rate` còn khá cao, nghĩa là hệ thống vẫn hay kéo memory không liên quan vào prompt.
- Chi phí token tăng nhẹ ở mode memory, đây là trade-off hợp lý vì prompt có thêm summary và các memory section.

## Kết luận

- Hệ thống đã chứng minh được khác biệt giữa `no-memory` và `with-memory`, nhưng retrieval/ranking vẫn cần tinh chỉnh để giảm false recall.
- Artifact chi tiết nằm ở:
  - `reports/results.json`
  - `reports/results.csv`
  - `BENCHMARK.md`
