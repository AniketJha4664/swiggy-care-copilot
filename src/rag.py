"""Policy chunking, embeddings, and retrieval."""

import json
import re
from pathlib import Path

import numpy as np

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


ROOT = Path(__file__).resolve().parents[1]

POLICY_PATH = ROOT / "data/raw/policies.md"
STORE_PATH = ROOT / "data/processed/policy_store.json"

EMBEDDING_MODEL = "all-MiniLM-L6-v2"


def section_chunker(text):
    """Split policies into P01-P12 sections."""

    matches = list(
        re.finditer(
            r"(?m)^##\s+(P\d{2})\b",
            text,
        )
    )

    chunks = []

    for i, match in enumerate(matches):

        start = match.start()

        end = (
            matches[i + 1].start()
            if i + 1 < len(matches)
            else len(text)
        )

        chunks.append({
            "chunk_id": match.group(1),
            "text": text[start:end].strip(),
        })

    assert len(chunks) == 12, (
        f"Expected 12 sections, found {len(chunks)}"
    )

    return chunks


def fixed_size_chunker(text, size=200):
    """Split raw policy text every 200 characters."""

    return [
        text[i:i + size]
        for i in range(0, len(text), size)
    ]


def cosine_sim(a, b):
    """Custom cosine similarity."""

    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)

    denominator = (
        np.linalg.norm(a) * np.linalg.norm(b)
    )

    if denominator == 0:
        return 0.0

    return float(
        np.dot(a, b) / denominator
    )


def build_store():

    text = POLICY_PATH.read_text(encoding="utf-8")

    chunks = section_chunker(text)

    model = SentenceTransformer(
        EMBEDDING_MODEL,
        device="cpu",
    )

    embeddings = model.encode(
        [chunk["text"] for chunk in chunks],
        convert_to_numpy=True,
    )

    assert embeddings.shape == (12, 384)

    store = []

    for chunk, embedding in zip(chunks, embeddings):

        store.append({
            "chunk_id": chunk["chunk_id"],
            "text": chunk["text"],
            "embedding": embedding.tolist(),
        })

    STORE_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    STORE_PATH.write_text(
        json.dumps(store, indent=2),
        encoding="utf-8",
    )

    return store


def load_store():

    if not STORE_PATH.exists():
        return build_store()

    return json.loads(
        STORE_PATH.read_text(encoding="utf-8")
    )


def retrieve(query, k=3, store=None):
    """Retrieve top-k policy sections."""

    if store is None:
        store = load_store()

    model = SentenceTransformer(
        EMBEDDING_MODEL,
        device="cpu",
    )

    query_embedding = model.encode(
        [query],
        convert_to_numpy=True,
    )[0]

    results = []

    for chunk in store:

        score = cosine_sim(
            query_embedding,
            chunk["embedding"],
        )

        results.append({
            "chunk_id": chunk["chunk_id"],
            "text": chunk["text"],
            "score": score,
        })

    results.sort(
        key=lambda x: x["score"],
        reverse=True,
    )

    return results[:k]


def keyword_retrieve(query, chunks, k=3):
    """Simple keyword-overlap retrieval baseline."""

    query_words = set(
        re.findall(r"[a-z]+", query.lower())
    )

    results = []

    for chunk in chunks:

        chunk_words = set(
            re.findall(
                r"[a-z]+",
                chunk["text"].lower(),
            )
        )

        score = len(
            query_words.intersection(chunk_words)
        )

        results.append({
            "chunk_id": chunk["chunk_id"],
            "text": chunk["text"],
            "score": score,
        })

    results.sort(
        key=lambda x: x["score"],
        reverse=True,
    )

    return results[:k]


def validate_cosine():

    rng = np.random.default_rng(42)

    vectors = rng.normal(size=(25, 384))

    differences = []

    for i in range(20):

        a = vectors[i]
        b = vectors[i + 1]

        custom = cosine_sim(a, b)

        sklearn_score = cosine_similarity(
            [a], [b]
        )[0, 0]

        differences.append(
            abs(custom - sklearn_score)
        )

    max_diff = max(differences)

    assert max_diff < 1e-6

    return max_diff


def main():

    text = POLICY_PATH.read_text(encoding="utf-8")

    sections = section_chunker(text)

    fixed_chunks = fixed_size_chunker(text)

    print("Section chunks:", len(sections))
    print("Fixed-size chunks:", len(fixed_chunks))

    print("\n=== SECTION IDS ===")
    print([c["chunk_id"] for c in sections])

    max_diff = validate_cosine()

    print("\nMaximum cosine difference:", max_diff)

    store = build_store()

    print("\nSaved policy store:", STORE_PATH)

    query = "What is the refund policy for late delivery?"

    results = retrieve(query, k=3, store=store)

    print("\n=== SAMPLE RETRIEVAL ===")

    for result in results:
        print(
            result["chunk_id"],
            round(result["score"], 4),
        )


if __name__ == "__main__":
    main()

