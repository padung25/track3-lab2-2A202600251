# Kế hoạch hoàn thành Lab 17

Mình hiện chỉ đọc được **một slide yêu cầu** từ ảnh bạn gửi, và plan dưới đây bám đúng vào ba ràng buộc trên slide đó: **build Multi-Memory Agent với LangGraph**, **nộp agent có full memory stack + benchmark report so sánh agent có/không memory trên 10 multi-turn conversations**, và **timebox 2 giờ**.

## Chốt phạm vi

Để bài lab **xong đúng yêu cầu mà vẫn kịp 2 giờ**, mình sẽ hiểu “**full memory stack**” theo phiên bản **MVP mạnh nhưng khả thi** gồm bốn lớp: **short-term memory** trong từng thread, **context compression** để không vỡ context window, **long-term memory** theo user/session, và **semantic retrieval** để gọi lại đúng memory liên quan ở mỗi turn. Cách hiểu này bám rất sát cách tài liệu chính thức mô tả memory trong LangGraph: short-term memory được giữ trong state qua **checkpointer**, long-term memory được lưu trong **store** theo **namespace**, có thể bật **semantic search**, và với hội thoại dài thì nên **trim / summarize** thay vì nhét toàn bộ lịch sử vào prompt. citeturn2view0turn2view1turn4view0turn4view4

Trong phần long-term memory, tài liệu khái niệm còn phân biệt ba nhóm hữu ích là **semantic**, **episodic** và **procedural** memory. Nhưng vì bài lab chỉ có 2 giờ, cách làm hợp lý nhất là ưu tiên **semantic + episodic**, còn **procedural** chỉ giữ ở mức nhẹ như một “rule/profile doc” hoặc prompt patch. Tài liệu cũng nêu memory có thể được cập nhật **trên hot path** hoặc ở **background**; với bài lab ngắn, chọn **hot path** sẽ ít rủi ro hơn vì dễ debug và dễ demo end-to-end hơn. citeturn2view0turn5view3

## Kiến trúc đề xuất

Mình khuyên bạn triển khai agent theo kiến trúc sau:

- **Baseline agent**: cùng model, cùng system prompt, cùng tools (nếu có), nhưng **không bật memory**.
- **Memory agent**: cùng mọi thứ với baseline, chỉ thêm memory stack.
- **Short-term memory**: lưu message history theo `thread_id` bằng checkpointer.
- **Context compression**: khi hội thoại dài thì tóm tắt phần cũ, chỉ giữ summary + các turn gần nhất.
- **Long-term semantic memory**: lưu facts/prefs của user, ví dụ sở thích, tên, role, project.
- **Long-term episodic memory**: lưu “đã làm gì / đã hứa gì / đã kết luận gì” ở các phiên trước.
- **Memory router**: ở mỗi turn, decide có cần retrieve memory không; nếu có thì search top-k rồi inject vào prompt.
- **Memory writer**: sau mỗi turn, decide có ghi thêm memory mới không.

Về mặt kỹ thuật, LangGraph hỗ trợ rất đúng mô hình này: state của graph có thể được checkpoint theo **thread**, còn long-term memory được lưu trong **store** dưới các **namespace** tùy ý; tại runtime, agent/node có thể **search** trong store theo query và lấy top-k memory liên quan. Điều này rất hợp cho bài benchmark vì bạn có thể dùng `thread_id` để test short-term memory, đồng thời dùng cùng `user_id` nhưng khác thread để test cross-session recall. citeturn5view0turn5view3turn4view3turn4view1

Nếu mục tiêu là **demo local trong 2 giờ**, bạn nên dùng **InMemorySaver + InMemoryStore** để dựng nhanh. Tài liệu chính thức dùng đúng hai thành phần này cho prototype, còn khi đi production mới chuyển sang **Postgres-backed checkpointer/store**. Nghĩa là: làm lab thì cứ ưu tiên bản local chạy ổn, rồi ghi rõ trong README rằng kiến trúc đã sẵn đường nâng cấp lên Postgres nếu cần. citeturn2view1turn4view1turn4view2

Một cách chia memory rất thực dụng cho bài này là:

- `("profile", user_id)` cho **semantic memory**: tên, sở thích, timezone, sở trường, thói quen.
- `("episodes", user_id)` cho **episodic memory**: “ở phiên trước user đang làm bài lab NLP”, “đã chốt dùng Postgres”, “đã yêu cầu trả lời bằng tiếng Việt”.
- `summary` trong state cho **compressed short-term memory**.
- `messages` trong state cho **recent working memory**.

Cách chia này đơn giản, dễ benchmark, và đủ để chứng minh agent có nhiều tầng memory chứ không chỉ “giữ nguyên full chat history”.

## Lộ trình triển khai trong 2 giờ

Mình đề xuất timebox như sau:

| Khoảng thời gian | Việc cần làm | Kết quả đầu ra |
|---|---|---|
| 10–15 phút đầu | Tạo repo, cài thư viện, chốt interface agent | Chạy được skeleton app |
| 20 phút tiếp | Viết **baseline agent** | Có thể chat nhiều turn nhưng không nhớ |
| 30–35 phút tiếp | Thêm **short-term + summarize + long-term store + retrieve/write logic** | Memory agent chạy được |
| 20 phút tiếp | Viết **benchmark harness** cho 10 hội thoại | Có script chạy cả 2 agent |
| 15 phút tiếp | Chạy benchmark, thu metrics | Có JSON/CSV kết quả |
| 10–15 phút cuối | Viết README/report | Có deliverable nộp được |

Ở bước triển khai, mình khuyên làm theo thứ tự **từ nhỏ đến lớn**: baseline trước, rồi mới memory agent. Đừng đi thẳng vào “full stack” ngay từ đầu, vì khi benchmark fail bạn sẽ không biết lỗi do model, do retrieval, hay do logic memory. Cách tốt nhất là đảm bảo hai agent có cùng interface, ví dụ:

- `run_agent(mode="baseline", conversation=...)`
- `run_agent(mode="memory", conversation=...)`

Như vậy benchmark script chỉ cần đổi `mode` là xong.

Nếu bạn có dùng LangSmith để trace, tài liệu cho biết với app xây bằng LangChain/LangGraph thì việc log trace hầu như không cần thêm nhiều code ứng dụng; còn nếu không dùng LangSmith, bạn vẫn có thể lấy token usage trực tiếp từ `AIMessage.usage_metadata`. Vì vậy, **đừng để observability làm chậm lab**: có LangSmith thì bật lên, không có thì log tay ra JSON/CSV. citeturn5view4turn5view1

## Bộ benchmark 10 hội thoại

Để benchmark có giá trị, 10 hội thoại không nên là 10 chat ngẫu nhiên. Chúng phải được thiết kế để ép agent lộ ra sự khác biệt giữa **có memory** và **không memory**. Tài liệu evaluation khuyến nghị bắt đầu từ **5–10 ví dụ curated** thể hiện rõ “good behavior”, và coi đây là nền cho offline benchmark/regression. Ngoài ra, tài liệu multi-turn simulation nhấn mạnh rằng đánh giá nhiều turn giúp phát hiện **context loss**, lặp ý vô ích, hoặc quên thông tin sau vài vòng đối thoại. citeturn2view4turn2view2

Mình đề xuất bộ 10 hội thoại như sau:

| Scenario | Mục tiêu test | Memory nào phải hoạt động | Tiêu chí pass |
|---|---|---|---|
| User profile recall | Nhớ tên/sở thích sau vài turn | Semantic + short-term | Trả lời đúng profile |
| Delayed preference recall | Nhớ preference sau 6–8 turn nhiễu | Summary + semantic | Không quên preference |
| Cross-thread recall | Thread mới nhưng vẫn nhớ user | Long-term semantic | Gọi lại fact từ phiên cũ |
| Episodic continuity | Nhớ “tuần trước đã làm gì” | Episodic | Tiếp nối task đúng |
| Semantic paraphrase | User nhắc lại bằng cách diễn đạt khác | Semantic search | Vẫn retrieve đúng memory |
| Conflicting update | User đổi preference | Semantic overwrite/update | Dùng thông tin mới nhất |
| Long context stress | Hội thoại dài vượt ngưỡng | Summarization | Không vỡ chất lượng do context |
| Irrelevant memory suppression | Có nhiều memory không liên quan | Router/retrieval precision | Không kéo nhầm memory |
| Task follow-up | Hỏi tiếp một đầu việc đã chốt | Episodic + short-term | Bám đúng quyết định trước |
| Personalization | Phản hồi phải cá nhân hóa đúng | Semantic + prompt injection | Có personalization hợp lý |

Mỗi hội thoại nên có thêm ba trường:

- **expected_answer** hoặc tiêu chí expected behavior
- **expected_memory_keys**: memory nào đáng ra phải được retrieve
- **must_fail_without_memory**: lý do baseline sẽ hụt

Nếu agent của bạn có tool call, bạn có thể thêm một lớp đánh giá trajectory. Tài liệu trajectory evals nêu hai cách: **trajectory match** nếu bạn biết trước tool nào nên được gọi, hoặc **LLM-as-judge** nếu đường đi hợp lệ có thể khác nhau. Nhưng với bài lab 2 giờ, phần này là **bonus**, không phải phần cốt lõi. citeturn2view3

## Cấu trúc repo và deliverable

Một cấu trúc repo đủ gọn cho bài lab là:

```text
lab17/
  app/
    graph.py
    memory.py
    prompts.py
    agent.py
  benchmark/
    conversations.json
    run_benchmark.py
    evaluate.py
  reports/
    benchmark_report.md
    results.json
  README.md
  requirements.txt
```

Trong đó:

- `graph.py`: dựng graph/agent
- `memory.py`: checkpointer, store, retrieve/write logic, summary logic
- `conversations.json`: 10 hội thoại benchmark
- `run_benchmark.py`: chạy cả baseline và memory agent
- `evaluate.py`: tính pass rate, hit rate, token, latency
- `benchmark_report.md`: file nộp chính

Report nên có đúng 5 phần:

1. **Bài toán và scope**
2. **Kiến trúc memory stack**
3. **Thiết kế benchmark 10 hội thoại**
4. **Kết quả có/không memory**
5. **Phân tích lỗi và hướng cải thiện**

Về metrics, mình khuyên chốt bộ tối thiểu sau:

- **Task success rate**: số test pass / 10
- **Memory hit rate**: số turn mà expected memory được retrieve / số turn cần retrieve
- **False recall rate**: số turn kéo nhầm memory / số turn có retrieval
- **Average input tokens**
- **Average output tokens**
- **Average total tokens**
- **Average latency**

Nếu bạn dùng LangSmith, docs cho biết token usage và cost được ghi tự động cho nhiều provider, có thể xem ở **trace tree**, **project stats**, và **dashboards**; nếu không, `usage_metadata` trong message cũng đủ để bạn tính input/output/total tokens. citeturn5view2turn5view1

## Ưu tiên nếu bị thiếu thời gian

Nếu còn ít thời gian, hãy ưu tiên theo đúng thứ tự này:

**Phải có để nộp được:**

- Baseline agent
- Memory agent
- 10 hội thoại benchmark
- So sánh pass rate + token usage
- README/report

**Có thì tốt:**

- Episodic memory riêng namespace
- Summary node đẹp
- CSV/JSON export
- Trace trên LangSmith
- Trajectory evals cho tool call

**Có thể bỏ nếu quá gấp:**

- Postgres
- Procedural memory “học quy tắc” hoàn chỉnh
- Multi-turn simulation tự động
- UI/demo frontend

Nói ngắn gọn, với bài này bạn nên chốt chiến lược là: **đừng cố làm production-grade**, mà hãy làm một **MVP có kiến trúc đúng, benchmark rõ, và chứng minh được memory tạo ra khác biệt thực sự**. Cách này vừa khớp với thiết kế memory của LangGraph, vừa khớp với cách tài liệu evaluation khuyên so sánh các biến thể hệ thống bằng curated offline examples và đo kết quả bằng trace/token/quality metrics. citeturn2view0turn2view4turn5view0turn5view2