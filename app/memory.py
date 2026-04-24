"""Memory helpers for semantic, episodic, and summary layers."""

from __future__ import annotations

import os
import re
import time
import uuid
from dataclasses import dataclass
from typing import Any

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore
from langchain_openai import OpenAIEmbeddings

try:
    import chromadb
except ImportError:  # pragma: no cover - optional backend
    chromadb = None

try:
    from langchain.embeddings import init_embeddings
except ImportError:  # pragma: no cover - older installs may not expose this helper
    init_embeddings = None


PROFILE_NAMESPACE = "profile"
EPISODE_NAMESPACE = "episodes"
SEMANTIC_NAMESPACE = "semantic"
DEFAULT_TOP_K = 2
SEMANTIC_COLLECTION_NAME = "lab2_semantic_memory"


@dataclass(frozen=True)
class MemoryRecord:
    key: str
    value: dict[str, Any]


class ShortTermMemoryBackend:
    """Dedicated backend for thread-scoped short-term memory."""

    def __init__(self) -> None:
        self._checkpointer = InMemorySaver()

    @property
    def checkpointer(self) -> InMemorySaver:
        return self._checkpointer


class ProfileMemoryBackend:
    """Dedicated KV backend for durable user profile facts."""

    def __init__(self) -> None:
        self._data: dict[str, dict[str, dict[str, Any]]] = {}

    def upsert(self, user_id: str, records: list[MemoryRecord]) -> None:
        if not records:
            return
        user_profile = self._data.setdefault(user_id, {})
        for record in records:
            user_profile[record.key] = record.value

    def query(self, user_id: str, query: str, limit: int = DEFAULT_TOP_K) -> list[dict[str, Any]]:
        ranked: list[dict[str, Any]] = []
        requested_slots = detect_profile_slots(query)
        for key, value in self._data.get(user_id, {}).items():
            if requested_slots and value.get("slot") not in requested_slots:
                continue
            score = score_profile_record(query, value)
            if score > 0:
                ranked.append({"kind": "profile", "score": float(score), "key": key, "value": value})
        ranked.sort(key=lambda entry: (entry["score"], entry["value"].get("updated_at", 0.0)), reverse=True)
        return filter_ranked_memories(ranked, top_k=limit, min_score=4)


class EpisodicMemoryBackend:
    """Dedicated append-only backend for episodic memory."""

    def __init__(self) -> None:
        self._episodes: dict[str, list[MemoryRecord]] = {}

    def append(self, user_id: str, record: MemoryRecord | None) -> None:
        if record is None:
            return
        self._episodes.setdefault(user_id, []).append(record)

    def query(self, user_id: str, query: str, limit: int = DEFAULT_TOP_K) -> list[dict[str, Any]]:
        ranked: list[dict[str, Any]] = []
        topics = detect_episodic_topics(query)
        for record in self._episodes.get(user_id, []):
            record_tags = set(record.value.get("tags", []))
            if topics and not (topics & record_tags or {"production", "database"} & record_tags):
                continue
            score = score_episode_record(query, record.value)
            if score > 0:
                ranked.append({"kind": "episodic", "score": float(score), "key": record.key, "value": record.value})
        ranked.sort(key=lambda entry: (entry["score"], entry["value"].get("updated_at", 0.0)), reverse=True)
        return filter_ranked_memories(ranked, top_k=limit, min_score=5)


class SemanticMemoryBackend:
    """Dedicated semantic memory backend backed by Chroma when available."""

    def __init__(self) -> None:
        self._cache: dict[str, dict[str, dict[str, Any]]] = {}
        self._embeddings = self._create_embeddings()
        self._collection = self._create_collection()

    def _create_embeddings(self) -> OpenAIEmbeddings | None:
        api_key = os.getenv("OPENAI_API_KEY")
        base_url = os.getenv("OPENAI_BASE_URL") or os.getenv("LMSTUDIO_BASE_URL")
        if not api_key:
            return None
        kwargs: dict[str, Any] = {
            "model": os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"),
            "api_key": api_key,
        }
        if base_url:
            kwargs["base_url"] = base_url.rstrip("/")
        try:
            return OpenAIEmbeddings(**kwargs)
        except Exception:
            return None

    def _create_collection(self) -> Any | None:
        if chromadb is None:
            return None
        try:
            persist_dir = os.getenv("CHROMA_PERSIST_DIR", ".chroma")
            client = chromadb.PersistentClient(path=persist_dir)
            return client.get_or_create_collection(name=SEMANTIC_COLLECTION_NAME)
        except Exception:
            return None

    def upsert(self, user_id: str, records: list[MemoryRecord]) -> None:
        if not records:
            return

        user_cache = self._cache.setdefault(user_id, {})
        for record in records:
            user_cache[record.key] = record.value

        if self._collection is None:
            return

        ids = [f"{user_id}:{record.key}" for record in records]
        documents = [record.value["text"] for record in records]
        metadatas = []
        for record in records:
            metadata = {
                "user_id": user_id,
                "memory_key": record.key,
                "slot": str(record.value.get("slot", "")),
                "value": str(record.value.get("value", "")),
                "updated_at": float(record.value.get("updated_at", time.time())),
            }
            tags = record.value.get("tags", [])
            if tags:
                metadata["tags"] = ",".join(str(tag) for tag in tags)
            metadatas.append(metadata)

        if self._embeddings is not None:
            embeddings = self._embeddings.embed_documents(documents)
            self._collection.upsert(
                ids=ids,
                documents=documents,
                metadatas=metadatas,
                embeddings=embeddings,
            )
        else:
            self._collection.upsert(ids=ids, documents=documents, metadatas=metadatas)

    def query(self, user_id: str, query: str, limit: int = DEFAULT_TOP_K) -> list[dict[str, Any]]:
        topics = detect_semantic_topics(query)
        if self._collection is not None and self._embeddings is not None:
            try:
                results = self._collection.query(
                    query_embeddings=[self._embeddings.embed_query(query)],
                    n_results=max(limit * 3, 6),
                    where={"user_id": user_id},
                )
                documents = results.get("documents", [[]])[0]
                metadatas = results.get("metadatas", [[]])[0]
                distances = results.get("distances", [[]])[0]
                ranked = []
                for document, metadata, distance in zip(documents, metadatas, distances):
                    score = max(0.0, 1.0 - float(distance))
                    tags = metadata.get("tags", "").split(",") if metadata.get("tags") else []
                    if topics and not (topics & set(tags)):
                        continue
                    if topics and any(topic in document.lower() for topic in topics):
                        score += 0.15
                    ranked.append(
                        {
                            "kind": "semantic",
                            "score": score,
                            "key": metadata.get("memory_key", ""),
                            "value": {
                                "slot": metadata.get("slot", ""),
                                "text": document,
                                "value": metadata.get("value", ""),
                                "tags": tags,
                                "updated_at": metadata.get("updated_at", 0.0),
                            },
                        }
                    )
                ranked.sort(key=lambda entry: (entry["score"], entry["value"].get("updated_at", 0.0)), reverse=True)
                return [item for item in ranked if item["score"] >= 0.35][:limit]
            except Exception:
                pass

        return self._lexical_query(user_id, query, limit=limit)

    def _lexical_query(self, user_id: str, query: str, limit: int) -> list[dict[str, Any]]:
        ranked: list[dict[str, Any]] = []
        topics = detect_semantic_topics(query)
        for key, value in self._cache.get(user_id, {}).items():
            record_tags = set(value.get("tags", []))
            if topics and not (topics & record_tags):
                continue
            score = score_semantic_record(query, value)
            if score > 0:
                ranked.append({"kind": "semantic", "score": float(score), "key": key, "value": value})
        ranked.sort(key=lambda entry: (entry["score"], entry["value"].get("updated_at", 0.0)), reverse=True)
        return [item for item in ranked if item["score"] >= 4][:limit]


def create_store(enable_semantic_search: bool = True) -> InMemoryStore:
    """Create an in-memory store with optional semantic search support."""
    base_url = os.getenv("OPENAI_BASE_URL") or os.getenv("LMSTUDIO_BASE_URL")
    api_key = os.getenv("OPENAI_API_KEY")

    # If we are using a local OpenAI-compatible endpoint without embedding support,
    # prefer deterministic lexical retrieval instead of failing on embeddings setup.
    if base_url and not api_key:
        return InMemoryStore()

    if enable_semantic_search and init_embeddings is not None:
        try:
            embeddings = init_embeddings("openai:text-embedding-3-small")
            return InMemoryStore(index={"embed": embeddings, "dims": 1536})
        except Exception:
            # Fall back to lexical retrieval when embeddings are unavailable.
            pass
    return InMemoryStore()


def profile_namespace(user_id: str) -> tuple[str, ...]:
    return (PROFILE_NAMESPACE, user_id)


def episode_namespace(user_id: str) -> tuple[str, ...]:
    return (EPISODE_NAMESPACE, user_id)


def semantic_namespace(user_id: str) -> tuple[str, ...]:
    return (SEMANTIC_NAMESPACE, user_id)


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip())


def tokenize(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def clip_text(text: str, max_chars: int = 160) -> str:
    clean = normalize_text(text)
    if len(clean) <= max_chars:
        return clean
    return clean[: max_chars - 3].rstrip() + "..."


def extract_query_terms(query: str) -> set[str]:
    return tokenize(normalize_text(query))


def detect_profile_slots(query: str) -> set[str]:
    lowered = query.lower()
    slot_map = {
        "name": ["my name", "name", "tên tôi", "who am i", "call me"],
        "language": ["language", "ngôn ngữ", "reply", "respond", "vietnamese", "english"],
        "project": ["project", "dự án", "working on", "building"],
        "drink_preference": ["drink", "coffee", "tea", "favorite drink", "đồ uống"],
        "food_preference": ["food", "hungry", "pizza", "favorite food", "ăn gì"],
        "allergy": ["allergy", "allergic", "dị ứng", "avoid", "milk", "soy"],
        "role": ["role", "job", "work as", "vai trò"],
        "timezone": ["timezone", "time zone", "múi giờ"],
        "framework": ["framework", "langgraph", "postgres", "sqlite"],
    }
    return {slot for slot, hints in slot_map.items() if any(hint in lowered for hint in hints)}


def detect_semantic_topics(query: str) -> set[str]:
    lowered = query.lower()
    topic_map = {
        "food": ["hungry", "food", "eat", "pizza", "ăn"],
        "drink": ["drink", "coffee", "tea", "đồ uống"],
        "report": ["report", "pass rate", "token", "benchmark", "metric"],
        "production": ["production", "demo", "postgresql", "inmemorystore"],
        "allergy": ["allergy", "allergic", "avoid", "dị ứng"],
    }
    return {topic for topic, hints in topic_map.items() if any(hint in lowered for hint in hints)}


def detect_episodic_topics(query: str) -> set[str]:
    lowered = query.lower()
    topic_map = {
        "decision": ["decide", "decided", "chosen", "chose", "đã chọn", "quyết định"],
        "session": ["earlier", "previous", "last time", "session trước", "phiên trước", "fresh session"],
        "production": ["production", "demo", "postgresql", "inmemorystore"],
        "project": ["project", "report", "lab"],
    }
    return {topic for topic, hints in topic_map.items() if any(hint in lowered for hint in hints)}


def should_retrieve_profile_memory(query: str) -> bool:
    lowered = query.lower()
    cues = [
        "my name",
        "tên tôi",
        "who am i",
        "tôi là ai",
        "project",
        "dự án",
        "prefer",
        "thích",
        "favorite",
        "dị ứng",
        "allergic",
        "language",
        "ngôn ngữ",
        "timezone",
        "role",
    ]
    return any(cue in lowered for cue in cues)


def should_retrieve_episodic_memory(query: str) -> bool:
    lowered = query.lower()
    cues = [
        "earlier",
        "before",
        "previous",
        "last time",
        "we decided",
        "we chose",
        "ở session trước",
        "phiên trước",
        "trước đó",
        "đã chọn gì",
        "đã quyết định",
        "earlier session",
        "fresh session",
        "continue",
    ]
    return any(cue in lowered for cue in cues)


def should_retrieve_semantic_memory(query: str) -> bool:
    lowered = query.lower()
    cues = [
        "hungry",
        "recommend",
        "gợi ý",
        "nên ăn gì",
        "production",
        "demo",
        "compare",
        "report",
        "token",
        "pass rate",
        "constraint",
        "avoid",
        "allergy",
    ]
    return any(cue in lowered for cue in cues)


def should_write_memory(user_text: str) -> bool:
    lowered = user_text.lower()
    durable_cues = [
        "my name is",
        "call me",
        "reply in",
        "answer in",
        "i am working on",
        "my project is",
        "i'm building",
        "i prefer",
        "my favorite",
        "allergic to",
        "choose",
        "decide",
        "remember that",
        "for production",
        "for the demo",
        "constraint",
        "always",
        "never",
    ]
    return any(cue in lowered for cue in durable_cues)


def slot_description(slot: str, value: str) -> str:
    templates = {
        "name": "User's name is {value}.",
        "language": "User prefers responses in {value}.",
        "timezone": "User's timezone is {value}.",
        "role": "User's role is {value}.",
        "project": "User is working on {value}.",
        "allergy": "User is allergic to {value}.",
        "food_preference": "User prefers {value}.",
        "drink_preference": "User prefers {value}.",
        "framework": "User prefers {value}.",
    }
    template = templates.get(slot, "User preference: {value}.")
    return template.format(value=value)


def extract_profile_memories(user_text: str) -> list[MemoryRecord]:
    """Extract durable profile-like memories from the latest user turn."""
    text = normalize_text(user_text)
    lowered = text.lower()
    records: list[MemoryRecord] = []

    patterns = [
        ("name", r"(?:my name is|i am|i'm|call me)\s+([A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+)*)"),
        ("timezone", r"(?:my timezone is|i am in timezone)\s+([A-Za-z0-9_+\-/:]+)"),
        ("role", r"(?:i work as|i am a|my role is)\s+([A-Za-z][A-Za-z0-9 _-]{2,40})"),
        ("project", r"(?:i am working on|my project is|i'm building)\s+([A-Za-z0-9 _-]{3,60})"),
        ("allergy", r"(?:i am allergic to|i'm allergic to)\s+([A-Za-z][A-Za-z0-9 _-]{2,40})"),
    ]
    for slot, pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            value = normalize_text(match.group(1).rstrip("."))
            records.append(
                MemoryRecord(
                    key=slot,
                    value={
                        "slot": slot,
                        "text": slot_description(slot, value),
                        "value": value,
                        "updated_at": time.time(),
                    },
                )
            )

    preference_rules = [
        ("language", ["reply in", "respond in", "answer in"], ["vietnamese", "english"]),
        ("framework", ["use", "prefer"], ["langgraph", "postgres", "sqlite", "fastapi"]),
        ("food_preference", ["i like", "my favorite food is"], ["pizza", "pho", "sushi", "pasta"]),
        ("drink_preference", ["i prefer", "my favorite drink is"], ["coffee", "tea", "matcha"]),
    ]
    for slot, triggers, candidates in preference_rules:
        if not any(trigger in lowered for trigger in triggers):
            continue
        for candidate in candidates:
            if candidate in lowered:
                value = candidate
                records.append(
                    MemoryRecord(
                        key=slot,
                        value={
                            "slot": slot,
                            "text": slot_description(slot, value),
                            "value": value,
                            "updated_at": time.time(),
                        },
                    )
                )
                break

    if "reply in vietnamese" in lowered or "answer in vietnamese" in lowered:
        records.append(
            MemoryRecord(
                key="language",
                value={
                    "slot": "language",
                    "text": slot_description("language", "Vietnamese"),
                    "value": "Vietnamese",
                    "updated_at": time.time(),
                },
            )
        )
    if "reply in english" in lowered or "answer in english" in lowered:
        records.append(
            MemoryRecord(
                key="language",
                value={
                    "slot": "language",
                    "text": slot_description("language", "English"),
                    "value": "English",
                    "updated_at": time.time(),
                },
            )
        )

    correction_match = re.search(r"(?:correction|update that|actually)[: ]+.*allergic to\s+([A-Za-z][A-Za-z0-9 _-]{2,40})", text, flags=re.IGNORECASE)
    if correction_match:
        value = normalize_text(correction_match.group(1).replace("not ", "").rstrip("."))
        records.append(
            MemoryRecord(
                key="allergy",
                value={
                    "slot": "allergy",
                    "text": slot_description("allergy", value),
                    "value": value,
                    "updated_at": time.time(),
                },
            )
        )

    deduped: dict[str, MemoryRecord] = {record.key: record for record in records}
    return list(deduped.values())


def extract_semantic_memories(user_text: str, profile_records: list[MemoryRecord]) -> list[MemoryRecord]:
    """Create a semantic memory namespace distinct from profile and episodes."""
    text = normalize_text(user_text)
    lowered = text.lower()
    records: list[MemoryRecord] = []
    now = time.time()

    for record in profile_records:
        slot = record.value["slot"]
        value = record.value["value"]
        if slot == "food_preference":
            records.append(
                MemoryRecord(
                    key=f"semantic_food_{value}",
                    value={
                        "slot": "semantic_food",
                        "text": f"If the user mentions being hungry, recommend {value}.",
                        "value": value,
                        "tags": ["food", "hungry", value],
                        "updated_at": now,
                    },
                )
            )
        elif slot == "drink_preference":
            records.append(
                MemoryRecord(
                    key=f"semantic_drink_{value}",
                    value={
                        "slot": "semantic_drink",
                        "text": f"If the user asks for a drink recommendation, prefer {value}.",
                        "value": value,
                        "tags": ["drink", "recommendation", value],
                        "updated_at": now,
                    },
                )
            )
        elif slot == "allergy":
            records.append(
                MemoryRecord(
                    key="semantic_allergy",
                    value={
                        "slot": "semantic_allergy",
                        "text": f"Avoid suggesting items containing {value} because the user is allergic to it.",
                        "value": value,
                        "tags": ["allergy", "avoid", value],
                        "updated_at": now,
                    },
                )
            )

    semantic_rules = [
        (
            "semantic_report_metrics",
            ["pass rate", "token usage"],
            "The report should compare pass rate and total token usage.",
            ["report", "pass", "token", "metrics"],
        ),
        (
            "semantic_prod_postgres",
            ["postgresql for production"],
            "For production, the agreed database choice is PostgreSQL.",
            ["postgresql", "production", "database"],
        ),
        (
            "semantic_demo_inmemory",
            ["inmemorystore for the demo"],
            "For the demo, the agreed memory backend is InMemoryStore.",
            ["inmemorystore", "demo", "memory"],
        ),
    ]
    for key, cues, snippet, tags in semantic_rules:
        if any(cue in lowered for cue in cues):
            records.append(
                MemoryRecord(
                    key=key,
                    value={
                        "slot": "semantic_rule",
                        "text": snippet,
                        "value": snippet,
                        "tags": tags,
                        "updated_at": now,
                    },
                )
            )

    if "hungry" in lowered and "preference" in lowered:
        records.append(
            MemoryRecord(
                key="semantic_hungry_preference",
                value={
                    "slot": "semantic_rule",
                    "text": "When the user mentions being hungry later, use their food preference memory.",
                    "value": "hungry_preference",
                    "tags": ["hungry", "food", "preference"],
                    "updated_at": now,
                },
            )
        )

    deduped: dict[str, MemoryRecord] = {record.key: record for record in records}
    return list(deduped.values())


def extract_episodic_memory(user_text: str, assistant_text: str, thread_id: str) -> MemoryRecord | None:
    """Capture task continuity or decisions worth recalling across sessions."""
    combined = normalize_text(f"User: {user_text} Assistant: {assistant_text}")
    lowered = combined.lower()
    tags: set[str] = set()

    keyword_map = {
        "postgres": "database",
        "sqlite": "database",
        "langgraph": "framework",
        "benchmark": "benchmark",
        "vietnamese": "language",
        "english": "language",
        "report": "deliverable",
        "memory": "memory",
    }
    for token, tag in keyword_map.items():
        if token in lowered:
            tags.add(tag)
            tags.add(token)

    decision_cues = ["decide", "choose", "use ", "will ", "next", "plan", "report"]
    should_store = bool(tags) or any(cue in lowered for cue in decision_cues)
    if not should_store:
        return None

    summary_text = clip_text(user_text, max_chars=140)
    return MemoryRecord(
        key=str(uuid.uuid4()),
        value={
            "slot": "episode",
            "text": f"In thread {thread_id}: {summary_text}",
            "thread_id": thread_id,
            "tags": sorted(tags),
            "updated_at": time.time(),
        },
    )


def score_profile_record(query: str, record: dict[str, Any]) -> int:
    query_lower = query.lower()
    slot = record.get("slot", "")
    score = len(extract_query_terms(query_lower) & tokenize(record.get("text", "")))

    slot_hints = {
        "name": ["my name", "who am i", "call me", "name"],
        "language": ["reply", "respond", "language", "vietnamese", "english"],
        "timezone": ["timezone", "time zone", "time"],
        "role": ["role", "job", "work"],
        "project": ["project", "building", "working on"],
        "allergy": ["allergy", "allergic", "avoid", "milk", "soy"],
        "food_preference": ["food", "eat", "hungry", "like"],
        "drink_preference": ["drink", "coffee", "tea", "prefer"],
        "framework": ["framework", "langgraph", "postgres", "sqlite", "use"],
    }
    if any(hint in query_lower for hint in slot_hints.get(slot, [])):
        score += 5
    if record.get("value", "").lower() in query_lower:
        score += 2
    requested_slots = detect_profile_slots(query_lower)
    if requested_slots and slot in requested_slots:
        score += 2
    return score


def score_episode_record(query: str, record: dict[str, Any]) -> int:
    score = len(extract_query_terms(query) & tokenize(record.get("text", "")))
    for tag in record.get("tags", []):
        if tag.lower() in query.lower():
            score += 3
    if any(term in query.lower() for term in ["before", "previous", "last time", "earlier", "decide", "chosen"]):
        score += 2
    if "thread " in record.get("text", "").lower() and "fresh session" in query.lower():
        score += 1
    if detect_episodic_topics(query) & set(record.get("tags", [])):
        score += 3
    return score


def score_semantic_record(query: str, record: dict[str, Any]) -> int:
    score = len(extract_query_terms(query) & tokenize(record.get("text", "")))
    for tag in record.get("tags", []):
        if tag.lower() in query.lower():
            score += 3
    if any(term in query.lower() for term in ["hungry", "recommend", "report", "production", "earlier", "compare", "allergy"]):
        score += 1
    if detect_semantic_topics(query) & set(record.get("tags", [])):
        score += 3
    return score


def filter_ranked_memories(
    ranked: list[dict[str, Any]],
    *,
    top_k: int = DEFAULT_TOP_K,
    min_score: int = 3,
) -> list[dict[str, Any]]:
    filtered = [entry for entry in ranked if entry["score"] >= min_score]
    return filtered[:top_k]


def retrieve_profile_memories(store: InMemoryStore, user_id: str, query: str, limit: int = DEFAULT_TOP_K) -> list[dict[str, Any]]:
    if not should_retrieve_profile_memory(query):
        return []
    results = list(store.search(profile_namespace(user_id), limit=20))
    ranked: list[dict[str, Any]] = []
    for item in results:
        score = score_profile_record(query, item.value)
        if score > 0:
            ranked.append({"kind": "profile", "score": score, "key": item.key, "value": item.value})
    ranked.sort(key=lambda entry: (entry["score"], entry["value"].get("updated_at", 0.0)), reverse=True)
    return filter_ranked_memories(ranked, top_k=limit, min_score=4)


def retrieve_episodic_memories(store: InMemoryStore, user_id: str, query: str, limit: int = DEFAULT_TOP_K) -> list[dict[str, Any]]:
    if not should_retrieve_episodic_memory(query):
        return []
    results = list(store.search(episode_namespace(user_id), limit=20))
    ranked: list[dict[str, Any]] = []
    for item in results:
        score = score_episode_record(query, item.value)
        if score > 0:
            ranked.append({"kind": "episodic", "score": score, "key": item.key, "value": item.value})
    ranked.sort(key=lambda entry: (entry["score"], entry["value"].get("updated_at", 0.0)), reverse=True)
    return filter_ranked_memories(ranked, top_k=limit, min_score=5)


def retrieve_semantic_memories(store: InMemoryStore, user_id: str, query: str, limit: int = DEFAULT_TOP_K) -> list[dict[str, Any]]:
    if not should_retrieve_semantic_memory(query):
        return []
    results = list(store.search(semantic_namespace(user_id), limit=20))
    ranked: list[dict[str, Any]] = []
    for item in results:
        score = score_semantic_record(query, item.value)
        if score > 0:
            ranked.append({"kind": "semantic", "score": score, "key": item.key, "value": item.value})
    ranked.sort(key=lambda entry: (entry["score"], entry["value"].get("updated_at", 0.0)), reverse=True)
    return filter_ranked_memories(ranked, top_k=limit, min_score=4)


def retrieve_memories(store: InMemoryStore, user_id: str, query: str, limit: int = 4) -> list[dict[str, Any]]:
    """Backward-compatible combined retrieval view."""
    profile_memories = retrieve_profile_memories(store, user_id, query, limit=limit)
    episodic_memories = retrieve_episodic_memories(store, user_id, query, limit=limit)
    semantic_memories = retrieve_semantic_memories(store, user_id, query, limit=limit)
    return profile_memories + episodic_memories + semantic_memories


def format_memory_section(memories: list[dict[str, Any]]) -> str:
    if not memories:
        return ""
    return "\n".join(f"- {memory['value']['text']}" for memory in memories)


def build_summary(messages: list[Any], keep_last_messages: int = 6) -> str:
    """Create a compact, deterministic summary of older conversation turns."""
    if len(messages) <= keep_last_messages:
        return ""

    older_messages = messages[:-keep_last_messages]
    user_points: list[str] = []
    assistant_points: list[str] = []

    for message in older_messages:
        content = getattr(message, "content", "")
        text = clip_text(str(content), max_chars=110)
        if not text:
            continue
        msg_type = getattr(message, "type", "")
        if msg_type == "human":
            user_points.append(text)
        elif msg_type == "ai":
            assistant_points.append(text)

    sections = []
    if user_points:
        sections.append("User context:\n" + "\n".join(f"- {point}" for point in user_points[:4]))
    if assistant_points:
        sections.append("Assistant progress:\n" + "\n".join(f"- {point}" for point in assistant_points[:4]))
    return "\n\n".join(sections)
