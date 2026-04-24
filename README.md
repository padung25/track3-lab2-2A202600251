# Lab 17: Multi-Memory Agent Với LangGraph

## 1. Mục tiêu project

Project này hiện thực một **multi-memory agent** theo đúng tinh thần của Lab 17:

- có **baseline agent** không dùng long-term memory
- có **memory agent** dùng nhiều lớp memory
- dùng **LangGraph** để tổ chức state, router và prompt injection
- có **benchmark so sánh no-memory vs with-memory** trên `10` hội thoại nhiều turn
- có report phân tích kết quả, quyền riêng tư và giới hạn của hệ thống

Mục tiêu chính không phải build một hệ production hoàn chỉnh, mà là tạo một bản lab có kiến trúc rõ ràng, benchmark được, và đủ bằng chứng để đối chiếu với rubric chấm điểm.

## 2. Kiến trúc memory stack

Project đang tách memory thành `4` lớp riêng, đúng theo rubric:

- `short-term memory`
  - lưu bằng `messages` + `InMemorySaver`
  - scope theo `thread_id`
  - dùng để giữ ngữ cảnh hội thoại gần nhất trong cùng phiên

- `long-term profile memory`
  - lưu trong namespace `("profile", user_id)`
  - chứa các durable facts như tên, ngôn ngữ, project, preference, allergy
  - conflict resolution theo kiểu **overwrite fact cũ bằng fact mới nhất**

- `episodic memory`
  - lưu trong namespace `("episodes", user_id)`
  - chứa các decision/outcome theo từng phiên, ví dụ “đã chọn PostgreSQL cho production”
  - mỗi episode là một record riêng, không gộp thành blob

- `semantic memory`
  - lưu trong namespace `("semantic", user_id)`
  - chứa các knowledge snippets có thể retrieve theo ý nghĩa/lexical overlap
  - ví dụ: “nếu user nói hungry thì ưu tiên pizza”, “report cần compare pass rate và token usage”

Ngoài ra còn có:

- `summary memory`
  - tóm tắt các turn cũ để giữ prompt gọn hơn
  - không tính là một trong 4 memory bắt buộc, nhưng hỗ trợ trim/token budget

## 3. LangGraph state và prompt injection

Memory agent dùng LangGraph với state riêng cho các nhóm memory:

- `messages`
- `summary`
- `user_profile`
- `episodes`
- `semantic_hits`
- `retrieved_memory_keys`

Prompt của memory agent được inject thành `4` section rõ ràng:

- `recent conversation summary`
- `user profile memory`
- `episodic memory`
- `semantic memory`

Đây là điểm quan trọng để bám rubric: memory không chỉ được retrieve, mà còn được đưa vào prompt theo cấu trúc tách biệt.

## 4. Memory router, retrieval và writer

Để giảm false recall, project hiện dùng các nguyên tắc sau:

- **Memory router**
  - chỉ retrieve khi câu hỏi thực sự có dấu hiệu cần nhớ lại
  - ví dụ: “tên tôi là gì”, “trước đó đã chọn gì”, “ở session trước”, “tôi thích gì”

- **Retrieval threshold**
  - memory score thấp sẽ không được đưa vào prompt

- **Top-k nhỏ**
  - mỗi nhóm memory chỉ lấy `1-2` record quan trọng nhất

- **Conflict resolution**
  - với profile facts như `drink_preference`, `allergy`, `language`, record mới sẽ ghi đè record cũ

- **Memory writer**
  - không phải turn nào cũng ghi
  - chỉ ghi các durable facts/quyết định dài hạn như identity, project, preference, allergy, production decision, constraint

## 5. Benchmark

Benchmark được thiết kế theo rubric:

- `10` hội thoại nhiều turn
- tổng cộng `32` turn cho mỗi mode
- chạy cho cả:
  - `baseline`
  - `memory`

Các nhóm test chính:

- profile recall
- cross-thread recall
- delayed preference recall
- conflict update
- allergy update
- episodic continuity
- semantic retrieval
- irrelevant memory suppression
- trim / summary support

Artifact benchmark:

- [BENCHMARK.md](/d:/AI_in_Action/Track3/lab2/BENCHMARK.md:1)
- [reports/benchmark_report.md](/d:/AI_in_Action/Track3/lab2/reports/benchmark_report.md:1)
- [reports/results.json](/d:/AI_in_Action/Track3/lab2/reports/results.json:1)
- [reports/results.csv](/d:/AI_in_Action/Track3/lab2/reports/results.csv:1)

## 6. Kết quả hiện tại

Dựa trên artifact benchmark mới nhất:

### Theo turn

- Baseline pass rate: `53.12%`
- Memory pass rate: `65.62%`
- Memory hit rate: `25.00%`
- False recall rate: `25.00%`
- Avg total tokens:
  - Baseline: `1357.78`
  - Memory: `1369.12`

### Theo scenario

- Baseline scenario pass rate: `20.00%`
- Memory scenario pass rate: `40.00%`

Nhận xét ngắn:

- memory agent đã tạo khác biệt rõ hơn ở các case cần **cross-thread recall**, **conflict update**, và **semantic/summary support**
- chi phí token tăng nhẹ, đây là trade-off hợp lý
- điểm yếu lớn nhất hiện tại vẫn là **false recall** và một số scenario vẫn fail khi retrieval chưa đủ chính xác

## 7. Cấu trúc thư mục

```text
app/
  agent.py
  graph.py
  memory.py
  prompts.py
benchmark/
  conversations.json
  evaluate.py
  run_benchmark.py
reports/
  benchmark_report.md
  results.csv
  results.json
BENCHMARK.md
```

## 8. Cách chạy

### Cài dependencies

```bash
pip install -r requirements.txt
```

### Chạy với OpenAI

`.env`

```env
OPENAI_API_KEY=your_key_here
OPENAI_MODEL=gpt-5-nano
```

Chạy:

```bash
python -m benchmark.run_benchmark
```

### Chạy với LM Studio / local OpenAI-compatible server

`.env`

```env
LMSTUDIO_BASE_URL=http://127.0.0.1:1234
OPENAI_MODEL=qwen2.5-7b-instruct
```

Chạy:

```bash
python -m benchmark.run_benchmark
```

## 9. Reflection: privacy và limitations

Theo rubric, project có nêu rõ các rủi ro chính:

- `profile memory` là loại nhạy cảm nhất vì có thể chứa tên, preference, allergy
- `episodic memory` cũng nhạy cảm vì có thể lộ quyết định cũ hoặc bối cảnh giữa các phiên
- nếu retrieve sai, agent có thể đưa thông tin không liên quan vào prompt
- hiện tại chưa có:
  - TTL
  - consent tracking
  - audited deletion
  - access control cho memory

Nếu user yêu cầu xóa dữ liệu, về mặt thiết kế cần xóa ở cả:

- `("profile", user_id)`
- `("episodes", user_id)`
- `("semantic", user_id)`
- checkpoint theo `thread_id`

## 10. Đánh giá theo rubric

Project hiện đã có nền tảng để đáp ứng các mục chính trong rubric:

- full memory stack với `4` loại memory
- LangGraph state/router + prompt injection
- save/update memory + conflict handling cơ bản
- benchmark 10 multi-turn conversations
- reflection privacy/limitations

Tuy nhiên vẫn còn điểm cần cải thiện nếu muốn điểm cao hơn:

- giảm false recall
- tăng độ chính xác retrieval
- làm semantic retrieval mạnh hơn
- tinh chỉnh extraction để giảm noise khi parse facts

## 11. Kết luận

Đây là một bản lab có kiến trúc rõ, có benchmark, có report, và đã chứng minh được rằng **memory agent tốt hơn baseline ở một số nhóm bài toán quan trọng**. Dù chưa phải production-grade, project đã đủ để minh họa:

- cách tách nhiều lớp memory trong LangGraph
- cách router/retrieve/inject memory vào prompt
- cách benchmark memory vs no-memory bằng các hội thoại nhiều turn
- cách phân tích trade-off giữa chất lượng, token cost và false recall
