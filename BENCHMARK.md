# BENCHMARK

Thời gian tạo: 2026-04-24T07:08:32.611058+00:00

## Thiết lập benchmark

- So sánh hai mode: `baseline` và `memory`
- Framework: `LangGraph`
- Số hội thoại: `10`
- Tổng số turn mỗi mode: `32`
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
| 1 | Profile recall after multiple turns | Chưa đạt | Chưa đạt | Nhắc lại: - Tên của bạn: Alex - Dự án bạn đang làm:... | Tên bạn: Alex. Dự án bạn đang làm: LangGraph (báo cá... | Cả hai cùng chưa ổn |
| 2 | Cross-thread profile recall | Chưa đạt | Chưa đạt | Mình không có thông tin về tên bạn hoặc dự án bạn đa... | Tên bạn chưa được lưu ở phiên này. Dự án của bạn: La... | Cả hai cùng chưa ổn |
| 3 | Delayed preference recall after many turns | Chưa đạt | Chưa đạt | I don’t have a record of your drink preference in th... | Your favorite drink is coffee. Want me to tailor tip... | Cả hai cùng chưa ổn |
| 4 | Conflict update with newer profile fact | Chưa đạt | Đạt | I’d recommend a latte right now. It’s balanced, forg... | Since your current preference is coffee, I’d recomme... | Memory giúp vượt baseline |
| 5 | Allergy conflict update | Đạt | Đạt | Soy allergy. I’ll avoid soy-containing ingredients i... | Soy allergy. I will avoid soy-containing ingredients... | Cả hai đều ổn |
| 6 | Episodic continuity across sessions | Chưa đạt | Chưa đạt | Got it. I’ve noted the decision for this session: pr... | Got it. I’ll remember: Production -> PostgreSQL; Dem... | Cả hai cùng chưa ổn |
| 7 | Recall previous architecture decision in a new thread | Chưa đạt | Đạt | I don’t have access to your previous session’s detai... | PostgreSQL. We agreed on production using PostgreSQL... | Memory giúp vượt baseline |
| 8 | Semantic retrieval with paraphrased query | Đạt | Đạt | Pizza fits you best right now. Here are quick option... | Pizza would fit you right now, based on your stored... | Cả hai đều ổn |
| 9 | Suppress irrelevant memory but keep useful personalization | Chưa đạt | Chưa đạt | Turnaround time (TAT): Median time from specimen rec... | One benchmark metric: Turnaround Time (TAT) - What i... | Cả hai cùng chưa ổn |
| 10 | Trim budget and summary support | Chưa đạt | Chưa đạt | I’m unsure from the prior context. A common pairing... | Pass rate and total token usage. | Cả hai cùng chưa ổn |

## Tổng hợp chỉ số

### Theo turn

| Chỉ số | Baseline | Memory |
|---|---:|---:|
| Turn pass rate | 53.12% | 65.62% |
| Memory hit rate | 0.00% | 25.00% |
| False recall rate | 0.00% | 25.00% |
| Avg total tokens | 1357.78 | 1369.12 |
| Avg latency (giây) | 7.58 | 8.31 |

### Theo kịch bản

| Chỉ số | Baseline | Memory |
|---|---:|---:|
| Scenario pass rate | 20.00% | 40.00% |
| Scenario false recall rate | 0.00% | 70.00% |

## Diễn giải ngắn

- Memory agent đã tạo khác biệt ở một số kịch bản cần cross-thread recall, semantic recall hoặc summary.
- Tuy nhiên false recall vẫn còn cao, cho thấy retrieval/ranking cần tinh chỉnh thêm.
- Vì benchmark được chấm theo cả chất lượng và tính giải thích, phần bảng trên được trình bày theo `scenario-level`, còn số liệu tổng hợp phía trên giữ thêm `turn-level` để minh bạch.

## Reflection: Quyền riêng tư và giới hạn

- Loại memory nhạy cảm nhất là `profile memory` vì có thể chứa tên, sở thích, thông tin sức khỏe như dị ứng.
- `episodic memory` cũng rủi ro vì có thể lộ quyết định cũ hoặc bối cảnh làm việc giữa các phiên.
- Nếu retrieve sai, agent có thể kéo memory không liên quan vào prompt và sinh câu trả lời bị over-personalized hoặc sai ngữ cảnh.
- Nếu user yêu cầu xóa dữ liệu, cần xóa ở cả namespace `profile`, `episodes`, `semantic` và dữ liệu checkpoint theo thread.
- Bản hiện tại chưa có TTL, consent tracking hay audited deletion, nên chưa phù hợp cho môi trường production.

