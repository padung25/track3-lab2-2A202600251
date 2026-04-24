# Lab 17: Multi-Memory Agent voi LangGraph

## Tong quan

Project nay xay dung mot `multi-memory agent` de so sanh hai che do:

- `baseline`: chi dua vao hoi thoai hien tai trong cung thread
- `memory`: ket hop short-term memory, profile memory, episodic memory, semantic memory va summary

Muc tieu cua bai lab khong phai la mot he production-grade, ma la mot ban MVP co kien truc ro rang, benchmark duoc, va co du artifact de doi chieu voi rubric.

## Muc tieu bai lam

Project tap trung vao 5 nhom yeu cau chinh:

- co day du memory stack thay vi chi nho trong thread hien tai
- dung `LangGraph` de to chuc state, retrieval va prompt injection
- co co che save/update memory va xu ly fact moi de hon fact cu
- co benchmark so sanh `no-memory` va `with-memory`
- co reflection ve privacy, false recall va gioi han he thong

## Kien truc memory

Ban memory agent hien tai tach thanh 4 backend/interface rieng biet:

### 1. Short-term memory

- Interface: `ShortTermMemoryBackend`
- Backend: `InMemorySaver`
- Vai tro: giu lich su message theo `thread_id`
- Muc dich: cho agent nho duoc cac turn gan nhat trong cung mot phien

### 2. Profile memory

- Interface: `ProfileMemoryBackend`
- Backend: key-value store theo `user_id`
- Luu cac fact ben vung nhu:
  - ten
  - ngon ngu
  - project
  - preference
  - allergy
- Conflict resolution: fact moi ghi de fact cu theo cung slot

### 3. Episodic memory

- Interface: `EpisodicMemoryBackend`
- Backend: append-only log theo `user_id`
- Luu cac su kien, quyet dinh, outcome cua cac phien truoc
- Vi du:
  - da chon PostgreSQL cho production
  - da thong nhat report can so sanh pass rate va token usage

### 4. Semantic memory

- Interface: `SemanticMemoryBackend`
- Backend: `ChromaDB`
- Co the query theo semantic similarity
- Neu khong co embedding backend phu hop thi fallback lexical retrieval
- Muc dich: luu cac knowledge snippet co the tai su dung, thay vi chi dua vao exact keyword

Ngoai 4 memory bat buoc, project con co:

- `summary memory`: tom tat hoi thoai cu de giam do dai prompt va ho tro trim context

## LangGraph Flow

Memory agent duoc to chuc theo flow:

1. nhan user message
2. router quyet dinh co can retrieve memory hay khong
3. retrieve tung loai memory tu backend rieng
4. inject memory vao prompt theo cac section tach biet
5. goi LLM sinh cau tra loi
6. writer quyet dinh co can ghi them memory hay khong

State chinh cua graph gom:

- `messages`
- `summary`
- `user_profile`
- `episodes`
- `semantic_hits`
- `retrieved_memory_keys`

## Prompt Injection

Prompt cua memory agent duoc tach thanh 4 section ro rang:

- `recent conversation summary`
- `user profile memory`
- `episodic memory`
- `semantic memory`

Cach tach nay giup de giai thich hon khi benchmark, va bam sat rubric hon viec gom tat ca vao mot khoi "long-term memory" chung.

## Retrieval va Memory Writer

De giam false recall, project dang dung cac nguyen tac sau:

- `memory router`
  - chi retrieve khi cau hoi that su co dau hieu can nho lai
  - vi du: "toi ten gi", "truoc do da chon gi", "o session truoc", "toi thich gi"

- `retrieval threshold`
  - memory score thap se bi loai, khong dua vao prompt

- `top-k nho`
  - moi loai memory chi lay 1-2 record quan trong nhat

- `topic-aware retrieval`
  - profile query uu tien dung slot
  - episodic query uu tien dung topic/tag
  - semantic query co post-filter va rerank

- `memory writer gate`
  - khong phai turn nao cung ghi
  - chi ghi identity, preference, project decision, constraint, allergy, chi dan dai han

## Benchmark

Project co benchmark de so sanh `baseline` va `memory` tren tap hoi thoai nhieu turn.

Artifact benchmark:

- [BENCHMARK.md](/d:/AI_in_Action/Track3/lab2/BENCHMARK.md:1)
- [reports/benchmark_report.md](/d:/AI_in_Action/Track3/lab2/reports/benchmark_report.md:1)
- [reports/results.json](/d:/AI_in_Action/Track3/lab2/reports/results.json:1)
- [reports/results.csv](/d:/AI_in_Action/Track3/lab2/reports/results.csv:1)

Bo benchmark hien tai bao gom cac nhom test chinh:

- profile recall
- cross-thread recall
- delayed preference recall
- conflict update
- episodic continuity
- semantic retrieval
- irrelevant memory suppression
- trim / summary support

## Ket qua tom tat

README nay dung bo ket qua benchmark truoc do, la bo so lieu minh dung de viet phan nhan xet va tu danh gia ban dau. Cac artifact trong repo co the phan anh mot lan chay moi hon.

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

Doc ket qua nay theo huong sau:

- memory agent tot hon baseline o ca `turn-level` va `scenario-level`
- chi phi token tang rat nhe, cho thay bo nho co them gia tri ma khong doi qua nhieu context cost
- `memory hit rate` cho thay agent da thuc su dung memory thay vi chi dua vao thread hien tai
- diem yeu lon nhat cua bo ket qua cu la `false recall`, nen retrieval van la huong can cai thien tiep

## Cau truc thu muc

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
README.md
```

## Cach chay

### 1. Cai dependencies

```bash
pip install -r requirements.txt
```

### 2. Chay voi OpenAI

Tao file `.env`:

```env
OPENAI_API_KEY=your_key_here
OPENAI_MODEL=gpt-5-nano
```

Chay benchmark:

```bash
python -m benchmark.run_benchmark
```

### 3. Chay voi LM Studio / local OpenAI-compatible server

Tao file `.env`:

```env
LMSTUDIO_BASE_URL=http://127.0.0.1:1234
OPENAI_MODEL=qwen2.5-7b-instruct
```

Chay benchmark:

```bash
python -m benchmark.run_benchmark
```

## Privacy va Limitations

Nhung rui ro chinh cua he thong:

- `profile memory` la loai nhay cam nhat vi co the chua ten, preference, allergy
- `episodic memory` co the lam lo quyet dinh cu hoac boi canh giua cac phien
- neu retrieve sai, agent co the dua memory khong lien quan vao prompt
- semantic memory co the keo ve snippet "gan dung chu de" nhung sai nhu cau turn hien tai

Ban hien tai chua co:

- TTL cho memory
- consent tracking
- audited deletion
- access control
- persistent profile/episodic store phuc tap hon cho production

Neu user yeu cau xoa du lieu, ve mat thiet ke can xoa du lieu o:

- profile backend
- episodic backend
- semantic backend
- short-term checkpoint theo thread

## Tu danh gia theo rubric

### 1. Full memory stack

Dat yeu cau co 4 loai memory tach biet:

- short-term
- profile
- episodic
- semantic

### 2. LangGraph state + prompt injection

Dat yeu cau:

- co state rieng cho memory
- co retrieval flow
- co summary
- co 4 section prompt injection ro rang

### 3. Save/update memory

Dat muc kha:

- co overwrite profile fact
- co episodic append
- co semantic upsert
- co memory writer gate

### 4. Benchmark

Dat yeu cau artifact:

- co benchmark report
- co BENCHMARK.md
- co JSON/CSV ket qua
- co so sanh baseline vs memory

### 5. Reflection

Da co privacy va limitation, nhung van chua o muc production-grade.

## Ket luan

Day la mot ban lab co kien truc ro rang va bam sat rubric:

- co 4 memory backend/interface rieng
- co LangGraph flow de retrieve va inject memory
- co benchmark so sanh `baseline` va `memory`
- co report va reflection de nop bai

Diem manh cua project la phan kien truc memory, benchmark co so sanh ro rang, va bo ket qua cu cho thay memory agent co cai thien do nhat dinh so voi baseline. Diem can tiep tuc cai thien la chat luong retrieval, do on dinh cua extraction, va false recall.
