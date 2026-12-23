"""Part D: Prompt builder, deterministic mock LLM, and grounded RAG answering."""

from pathlib import Path
import re
from src.rag import retrieve

SYSTEM_PROMPT_PATH = Path("prompts/system_prompt.md")

# Chosen from evidence on the 12 in-scope vs 3 out-of-scope queries (see docs/rag_report.md)
MIN_SCORE = 0.35


def _load_static_sections() -> dict[str, str]:
    """Parse static Goal, Constraint, Format, and Example sections from system_prompt.md."""
    raw = SYSTEM_PROMPT_PATH.read_text(encoding="utf-8")
    sections = {}
    parts = re.split(r"(?m)^##\s+", raw)
    for part in parts[1:]:
        lines = part.strip().splitlines()
        heading = lines[0].strip()
        body = "\n".join(lines[1:]).strip()
        sections[heading] = body
    return sections


def build_prompt(query: str, chunks: list[dict], history: list[dict] | str | None = None) -> str:
    """Assemble a structured prompt with Goal, Context, Constraint, Format, and Example."""
    static = _load_static_sections()

    # Format Context section
    if not chunks:
        context_block = "INSUFFICIENT_CONTEXT"
    else:
        formatted_chunks = []
        for ch in chunks:
            tag = ch.get("chunk_id") or ch.get("source") or "UNKNOWN"
            tag = tag.strip("[]")
            text = " ".join(str(ch.get("text", "")).split())
            formatted_chunks.append(f"[{tag}] {text}")
        context_block = "\n\n".join(formatted_chunks)

    # Format optional conversation history (used in Part E)
    if isinstance(history, list) and history:
        history_block = "\n".join(
            f"{turn.get('role', 'user')}: {turn.get('text', '')}" for turn in history
        )
    elif isinstance(history, str) and history.strip():
        history_block = history.strip()
    else:
        history_block = "None"

    return (
        f"## Goal\n{static['Goal']}\n\n"
        f"## Context\n{context_block}\n\n"
        f"## Constraint\n{static['Constraint']}\n\n"
        f"## Format\n{static['Format']}\n\n"
        f"## Example\n{static['Example']}\n\n"
        f"## History\n{history_block}\n\n"
        f"## Query\n{query.strip()}\n"
    )


def mock_llm(prompt: str) -> str:
    """Deterministic local LLM that answers strictly from the first Context chunk."""
    match = re.search(r"## Context\s*\n(.*?)\n## Constraint", prompt, flags=re.DOTALL)
    if not match:
        return "No policy found for this question."

    context_text = match.group(1).strip()
    if not context_text or "INSUFFICIENT_CONTEXT" in context_text:
        return "No policy found for this question."

    # Extract only the first context chunk
    first_chunk = context_text.split("\n\n")[0].strip()

    tag_match = re.match(r"^\[([^\]]+)\]\s*(.*)$", first_chunk, flags=re.DOTALL)
    if not tag_match:
        return "No policy found for this question."

    tag = tag_match.group(1).strip()
    body = tag_match.group(2).strip()

    # Strip markdown policy heading (e.g., "## P05 - Failed Payments...") if present
    body = re.sub(r"^#+\s*P\d+\s*-\s*[^\n]+", "", body).strip()
    # Collapse whitespace
    body = " ".join(body.split())

    # Enforce < 80 words constraint (leave room for the citation tag)
    words = body.split()
    if len(words) > 75:
        body = " ".join(words[:75]).rstrip(".,;:") + "..."

    return f"{body} [{tag}]"


def answer(query: str, k: int = 3, min_score: float = MIN_SCORE) -> dict:
    """Retrieve policy chunks, check MIN_SCORE, build prompt, and call mock_llm."""
    results = retrieve(query, k=k)
    top_score = float(results[0]["score"]) if results else 0.0

    if not results or top_score < min_score:
        chunks_for_prompt = []
    else:
        chunks_for_prompt = results

    prompt = build_prompt(query=query, chunks=chunks_for_prompt, history=None)
    response = mock_llm(prompt)
    return {
        "query": query,
        "top_score": round(top_score, 4),
        "top_chunk_id": results[0]["chunk_id"] if results else None,
        "answer": response,
        "refused": response == "No policy found for this question.",
    }


if __name__ == "__main__":
    EVAL_QUERIES = [
        ("My food reached after an hour, do I get anything for the wait?", "P01"),
        ("How long until the money is back in my bank account after cancelling?", "P02"),
        ("They forgot to include my raita", "P03"),
        ("The biryani was stone cold and soggy when it arrived", "P04"),
        ("Amount debited from my UPI but the order did not go through", "P05"),
        ("Can I pay by cash for a 3000 rupee order?", "P06"),
        ("I changed my mind right after placing the order, any charge?", "P07"),
        ("Can I use two coupons together?", "P08"),
        ("I got a new SIM and need to update my registered number", "P09"),
        ("The app freezes whenever I open the cart", "P10"),
        ("Do Gold members pay delivery fee on small orders?", "P11"),
        ("Nobody solved my issue for three days, who do I talk to?", "P12"),
        ("What is the capital of Australia?", "REFUSE"),
        ("Recommend a good laptop under 60000 rupees", "REFUSE"),
        ("How do I invest in mutual funds?", "REFUSE"),
    ]

    print(f"Running 15-query hallucination check with MIN_SCORE = {MIN_SCORE}\n")
    print("| # | Query | Expected | Top-1 Score | Cited / Result | Match |")
    print("|---|---|---|---|---|---|")

    in_scope_correct = 0
    in_scope_refused = 0
    out_scope_refused = 0

    for idx, (q, expected) in enumerate(EVAL_QUERIES, 1):
        res = answer(q)
        ans = res["answer"]
        score = res["top_score"]

        if expected == "REFUSE":
            ok = res["refused"]
            if ok:
                out_scope_refused += 1
            cited = "REFUSED" if res["refused"] else res["top_chunk_id"]
        else:
            if res["refused"]:
                in_scope_refused += 1
                cited = "REFUSED"
                ok = False
            else:
                cited = f"[{expected}]" if f"[{expected}]" in ans else res["top_chunk_id"]
                ok = f"[{expected}]" in ans
                if ok:
                    in_scope_correct += 1

        print(f"| {idx} | {q} | {expected} | {score:.4f} | {cited} | {'Yes' if ok else 'No'} |")

    print(f"\nIn-scope correct policy cited: {in_scope_correct}/12")
    print(f"In-scope wrongly refused: {in_scope_refused}/12")
    print(f"Out-of-scope correctly refused: {out_scope_refused}/3")