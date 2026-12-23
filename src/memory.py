""" Three-part Memory (buffer, key facts, vector recall) with token guard."""

import re
import numpy as np
from sentence_transformers import SentenceTransformer
from src.rag import cosine_sim

MAX_CONTEXT_TOKENS = 150
_EMBEDDER: SentenceTransformer | None = None


def _get_embedder() -> SentenceTransformer:
    global _EMBEDDER
    if _EMBEDDER is None:
        _EMBEDDER = SentenceTransformer("all-MiniLM-L6-v2")
    return _EMBEDDER


class Memory:
    """Conversation memory combining a token-bounded buffer, key facts, and vector recall."""

    def __init__(self, max_context_tokens: int = MAX_CONTEXT_TOKENS) -> None:
        self.max_context_tokens = max_context_tokens
        self.buffer: list[dict] = []
        self.key_facts: dict[str, str] = {}
        self.vector_memory: list[dict] = []
        self.user_turn_count: int = 0

    def _extract_facts(self, text: str) -> None:
        """Update key_facts from user message without overwriting with missing values."""
        name_match = re.search(r"\b(?:I am|My name is)\s+([A-Z][a-zA-Z]+)\b", text)
        if name_match:
            self.key_facts["name"] = name_match.group(1)

        city_match = re.search(r"\bfrom\s+([A-Z][a-zA-Z]+)\b", text)
        if city_match:
            self.key_facts["city"] = city_match.group(1)

        order_match = re.search(r"\b(ORD\d{6})\b", text)
        if order_match:
            self.key_facts["last_order_id"] = order_match.group(1)

    def add_user_turn(self, text: str) -> int:
        """Record a user turn in buffer, key_facts, and vector_memory; return 1-based turn number."""
        self.user_turn_count += 1
        self.buffer.append({"role": "user", "text": text})
        self._extract_facts(text)

        emb = _get_embedder().encode(text, convert_to_numpy=True)
        self.vector_memory.append(
            {"turn": self.user_turn_count, "text": text, "embedding": emb}
        )
        return self.user_turn_count

    def add_ai_turn(self, text: str) -> None:
        """Record an AI response in the conversation buffer."""
        self.buffer.append({"role": "AI", "text": text})

    def get_fact(self, key: str, default: str = "Unknown") -> str:
        """Safely retrieve a key fact using dict.get()."""
        return self.key_facts.get(key, default)

    def recall(self, query: str, k: int = 2, exclude_turn: int | None = None) -> list[dict]:
        """Return the k most similar past user turns by cosine similarity."""
        candidates = [
            item for item in self.vector_memory if item["turn"] != exclude_turn
        ]
        if not candidates:
            return []

        q_emb = _get_embedder().encode(query, convert_to_numpy=True)
        scored = []
        for item in candidates:
            score = cosine_sim(q_emb, item["embedding"])
            scored.append(
                {
                    "turn": item["turn"],
                    "text": item["text"],
                    "score": round(float(score), 4),
                }
            )
        scored.sort(key=lambda x: x["score"], reverse=True)
        return scored[:k]

    def history_for_prompt(self) -> tuple[list[dict], int, bool]:
        """Return most recent turns fitting within max_context_tokens, token count, and dropped flag."""
        kept: list[dict] = []
        total_tokens = 0

        for turn in reversed(self.buffer):
            turn_tokens = len(turn["text"].split())
            if total_tokens + turn_tokens > self.max_context_tokens:
                break
            kept.append(turn)
            total_tokens += turn_tokens

        kept.reverse()
        dropped_older = len(kept) < len(self.buffer)
        return kept, total_tokens, dropped_older