"""Care agent with Perceive-Reason-Act-Observe loop, tools, and memory."""

import re
from src.llm import MIN_SCORE, build_prompt, mock_llm
from src.memory import Memory
from src.text import classify_ticket
from src.tools import (
    check_delay_compensation,
    get_order_details,
    predict_refund_risk,
    search_policy,
)

ANY_ORD_PATTERN = re.compile(r"\bORD\d+\b", re.IGNORECASE)
VALID_ORD_PATTERN = re.compile(r"^ORD\d{6}$")


def _is_key_fact_memory_query(text: str) -> bool:
    low = text.lower()
    return any(
        phrase in low
        for phrase in ["remind me", "what is my name", "which order i complained", "my name"]
    )


def _is_vector_recall_query(text: str) -> bool:
    low = text.lower()
    return any(
        phrase in low
        for phrase in ["what did i ask earlier", "asked earlier", "earlier about"]
    )


def _mentions_lateness_or_comp(text: str) -> bool:
    low = text.lower()
    return any(
        w in low for w in ["compensation", "late", "delay", "delayed", "wait", "credit"]
    )


def run_agent(message: str, session: Memory | None = None) -> dict:
    """Run Perceive -> Reason -> Act -> Observe and return answer, trace, and metadata."""
    if session is None:
        session = Memory()

    trace: list[dict] = []

    # --- 1. VALIDATION: Empty / whitespace message ---
    if not isinstance(message, str) or not message.strip():
        refusal = "Please enter a valid message so I can help you."
        trace.append(
            {
                "thought": "Message is empty or whitespace-only; refuse without calling any tool.",
                "action": "refuse",
                "action_input": {"message": message},
                "observation": refusal,
            }
        )
        return {"answer": refusal, "trace": trace, "tools_called": [], "recalled": []}

    raw_text = message.strip()

    # --- 2. VALIDATION: Malformed order ID ---
    raw_ord_matches = ANY_ORD_PATTERN.findall(raw_text)
    for tok in raw_ord_matches:
        if not VALID_ORD_PATTERN.match(tok.upper()):
            refusal = (
                f"Sorry, '{tok}' is not a valid order ID. "
                "Order IDs must start with ORD followed by 6 digits (e.g., ORD000266)."
            )
            trace.append(
                {
                    "thought": f"Detected malformed order ID '{tok}'; refuse politely with zero tool calls.",
                    "action": "refuse",
                    "action_input": {"order_id": tok},
                    "observation": refusal,
                }
            )
            return {"answer": refusal, "trace": trace, "tools_called": [], "recalled": []}

    # --- 3. PERCEIVE ---
    turn_num = session.add_user_turn(raw_text)
    valid_order_id = raw_ord_matches[0].upper() if raw_ord_matches else None
    category, confidence = classify_ticket(raw_text)

    history_view, buffer_tokens, dropped_older = session.history_for_prompt()
    recalled = session.recall(raw_text, k=2, exclude_turn=turn_num)

    tools_called: list[str] = []
    context_chunks: list[dict] = []

    # --- 4. REASON & ACT ---
    if _is_key_fact_memory_query(raw_text):
        name = session.get_fact("name", "not provided")
        city = session.get_fact("city", "not provided")
        last_ord = session.get_fact("last_order_id", "none")
        fact_text = (
            f"Your name is {name} (from {city}), and the order you complained about is {last_ord}."
        )
        trace.append(
            {
                "thought": "User is asking for remembered personal/order facts; read from Memory.key_facts.",
                "action": "memory_key_facts",
                "action_input": {"keys": ["name", "city", "last_order_id"]},
                "observation": fact_text,
            }
        )
        context_chunks.append({"chunk_id": "MEMORY", "text": fact_text})

    elif _is_vector_recall_query(raw_text):
        if recalled:
            top = recalled[0]
            recall_text = (
                f"In turn {top['turn']} (similarity {top['score']}), you asked: \"{top['text']}\""
            )
        else:
            recall_text = "No earlier matching turn found in memory."
        trace.append(
            {
                "thought": "User is asking about an earlier question; retrieve via Memory.recall() vector memory.",
                "action": "memory_vector_recall",
                "action_input": {"query": raw_text, "k": 2},
                "observation": recalled,
            }
        )
        context_chunks.append({"chunk_id": "MEMORY", "text": recall_text})

    elif valid_order_id or (
        session.get_fact("last_order_id", "") and _mentions_lateness_or_comp(raw_text)
    ):
        target_oid = valid_order_id or session.get_fact("last_order_id")

        # Always call get_order_details first
        details = get_order_details(target_oid)
        tools_called.append("get_order_details")
        trace.append(
            {
                "thought": f"Valid order ID {target_oid} present/remembered; fetch order details first.",
                "action": "get_order_details",
                "action_input": {"order_id": target_oid},
                "observation": details,
            }
        )

        # If order not found, stop immediately with NO other tool calls
        if "error" in details:
            refusal = f"Sorry, I could not find order {target_oid} in our records. Please double-check the order ID."
            session.add_ai_turn(refusal)
            return {
                "answer": refusal,
                "trace": trace,
                "tools_called": tools_called,
                "buffer_tokens": buffer_tokens,
                "dropped_older": dropped_older,
                "recalled": recalled,
            }

        # Order exists -> check delay compensation (P01) and refund risk
        comp = check_delay_compensation(target_oid)
        tools_called.append("check_delay_compensation")
        trace.append(
            {
                "thought": f"Order {target_oid} found; check late-delivery compensation under policy P01.",
                "action": "check_delay_compensation",
                "action_input": {"order_id": target_oid},
                "observation": comp,
            }
        )

        risk = predict_refund_risk(target_oid)
        tools_called.append("predict_refund_risk")
        trace.append(
            {
                "thought": f"Evaluate refund risk for {target_oid} using model_v2.",
                "action": "predict_refund_risk",
                "action_input": {"order_id": target_oid},
                "observation": risk,
            }
        )

        summary = (
            f"Order {target_oid} arrived in {details['actual_delivery_min']} minutes "
            f"(promised {details['promised_eta_min']} minutes), a delay of {comp['delay_min']} minutes. "
            f"Under policy P01, the late-delivery compensation is INR {comp['compensation_inr']}. "
            f"Predicted refund risk is {risk['risk_probability']} (high risk: {risk['is_high_risk']})."
        )
        context_chunks.append({"chunk_id": "P01", "text": summary})

    elif re.match(r"^(hi|hello|hey)\b", raw_text.lower()) and not raw_text.endswith("?"):
        name = session.get_fact("name", "there")
        city = session.get_fact("city", "")
        city_part = f" from {city}" if city else ""
        greeting = f"Hello {name}{city_part}! I have noted your details. How can I help with your order today?"
        trace.append(
            {
                "thought": "User sent a greeting/introduction; acknowledge and store key facts.",
                "action": "memory_key_facts",
                "action_input": {"key_facts": dict(session.key_facts)},
                "observation": greeting,
            }
        )
        context_chunks.append({"chunk_id": "MEMORY", "text": greeting})

    else:
        pol = search_policy(raw_text)
        tools_called.append("search_policy")
        trace.append(
            {
                "thought": f"Classified as '{category}' ({confidence:.2f}) with no order ID; search policy handbook.",
                "action": "search_policy",
                "action_input": {"query": raw_text},
                "observation": pol["results"],
            }
        )
        if pol["results"] and pol["results"][0]["score"] >= MIN_SCORE:
            context_chunks.extend(pol["results"])

    # --- 5. OBSERVE & GENERATE ---
    facts_note = f"Key facts: {session.key_facts}" if session.key_facts else "Key facts: None"
    recall_note = f"Recalled turns: {recalled}" if recalled else "Recalled turns: None"
    history_lines = [facts_note, recall_note] + [
        f"{t['role']}: {t['text']}" for t in history_view
    ]
    prompt = build_prompt(
        query=raw_text,
        chunks=context_chunks,
        history="\n".join(history_lines),
    )
    final_answer = mock_llm(prompt)
    session.add_ai_turn(final_answer)

    return {
        "answer": final_answer,
        "trace": trace,
        "tools_called": tools_called,
        "buffer_tokens": buffer_tokens,
        "dropped_older": dropped_older,
        "recalled": recalled,
    }


if __name__ == "__main__":
    print("=== VALIDATION CASES ===")
    for label, msg in [
        ("Empty message", "   "),
        ("Malformed ID", "Where is ORD00026?"),
        ("Unknown ID", "ORD999999 never reached me"),
    ]:
        res = run_agent(msg, Memory())
        print(f"- **{label}** (`{msg}`): tools={res['tools_called']} | answer={res['answer']}")

    print("\n=== 12-TURN SCRIPTED SESSION ===")
    SCRIPT = [
        "Hi, I am Aarav from Pune.",
        "My order ORD000266 was very late.",
        "Will I get any compensation for it?",
        "Also what is the refund timeline for UPI?",
        "Can I use two promo codes next time?",
        "How do I change my registered mobile number?",
        "Do Gold members get free delivery?",
        "The app freezes on the cart page.",
        "What is the cancellation fee after the restaurant accepts?",
        "Is Cash on Delivery allowed for a 2500 rupee order?",
        "Remind me which order I complained about and what is my name?",
        "What did I ask earlier about changing my number?",
    ]
    sess = Memory()
    print("| Turn | User | Answer | Tools Called | Buffer Tokens | Dropped Older | Recalled |")
    print("|---|---|---|---|---|---|---|")
    for idx, msg in enumerate(SCRIPT, 1):
        res = run_agent(msg, sess)
        rec_str = ", ".join(f"T{r['turn']} ({r['score']})" for r in res["recalled"]) if res["recalled"] else "None"
        print(
            f"| {idx} | {msg} | {res['answer']} | {res['tools_called']} | "
            f"{res['buffer_tokens']} | {res['dropped_older']} | {rec_str} |"
        )

    print("\n=== 8 SINGLE-MESSAGE SCENARIOS ===")
    SCENARIOS = [
        ("ORD000266 was delivered so late, what do I get?", "delay 104, INR 100, P01"),
        ("Order ORD000047 arrived late", "delay 58, INR 50, P01"),
        ("ORD000009 reached after a long wait", "delay 30, INR 50, P01"),
        ("ORD000001 was a bit late", "delay 29, INR 0"),
        ("ORD000002 was fine, just checking the status", "delay 8, INR 0"),
        ("ORD999999 never reached me", "only get_order_details, polite refusal"),
        ("Where is ORD00026?", "no tool called, polite refusal"),
        ("How long does a card refund take?", "search_policy, P02 cited"),
    ]
    print("| # | Message | Expected | Tools Called | Answer |")
    print("|---|---|---|---|---|")
    for idx, (msg, exp) in enumerate(SCENARIOS, 1):
        res = run_agent(msg, Memory())
        print(f"| {idx} | {msg} | {exp} | {res['tools_called']} | {res['answer']} |")