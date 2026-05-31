import re
import anthropic
import os

client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))

DRAFT_MODEL  = "claude-haiku-4-5"
TARGET_MODEL = "claude-sonnet-4-5"


def tokenize(text: str) -> list[str]:
    """Split text into word-level tokens."""
    return re.findall(r"\S+|\s+", text)


def draft_tokens(prompt: str, context: str, k: int) -> list[str]:
    """Ask the draft model (Haiku) to generate k tokens."""
    full_prompt = prompt
    if context:
        full_prompt += f"\n\nContinue this (only output the continuation, no preamble):\n{context}"

    response = client.messages.create(
        model=DRAFT_MODEL,
        max_tokens=k * 3,   # a little slack
        messages=[{"role": "user", "content": full_prompt}],
    )
    text = response.content[0].text
    return tokenize(text)[:k]


def verify_tokens(
    prompt: str,
    context: str,
    draft: list[str],
    threshold: float,
) -> dict:
    """
    Ask the target model (Sonnet) to verify the draft tokens.
    Returns which tokens are accepted/rejected and a correction if needed.
    """
    draft_text = "".join(draft)
    verify_prompt = (
        f"{prompt}\n\n"
        f"Text generated so far: {context}\n"
        f"Proposed continuation: {draft_text}\n\n"
        "Continue naturally from the text generated so far "
        "(output only the continuation)."
    )
    response = client.messages.create(
        model=TARGET_MODEL,
        max_tokens=len(draft) * 4,
        messages=[{"role": "user", "content": verify_prompt}],
    )
    target_text = response.content[0].text
    target_tokens = tokenize(target_text)

    accepted = []
    rejected_idx = -1
    corrected_token = None

    for i, dtok in enumerate(draft):
        ttok = target_tokens[i] if i < len(target_tokens) else ""
        d = dtok.strip().lower()
        t = ttok.strip().lower()

        # Similarity heuristic (replace with real logprobs when running locally)
        if d == t:
            sim = 1.0
        elif t and (d in t or t in d):
            sim = 0.75
        else:
            sim = 0.2

        if sim >= threshold:
            accepted.append(dtok)
        else:
            rejected_idx = i
            corrected_token = ttok if ttok else None
            break

    return {
        "draft":           draft,
        "accepted":        accepted,
        "rejected_idx":    rejected_idx,
        "corrected_token": corrected_token,
        "target_sample":   target_tokens[:len(draft) + 1],
    }


def run_speculative_decoding(
    prompt: str,
    k: int = 4,
    threshold: float = 0.5,
    max_steps: int = 6,
) -> dict:
    """
    Full speculative decoding loop.
    Returns steps (for visualization) + final output text.
    """
    context = ""
    steps = []
    total_accepted = 0
    total_rejected = 0

    for step in range(1, max_steps + 1):
        # 1. Draft
        draft = draft_tokens(prompt, context, k)
        if not draft:
            break

        # 2. Verify
        result = verify_tokens(prompt, context, draft, threshold)

        # 3. Update context
        context += " ".join(result["accepted"])
        if result["corrected_token"]:
            context = context +" "+result["corrected_token"]

        total_accepted += len(result["accepted"])
        if result["rejected_idx"] >= 0:
            total_rejected += 1

        steps.append({
            "step":            step,
            "draft":           result["draft"],
            "accepted":        result["accepted"],
            "rejected_idx":    result["rejected_idx"],
            "corrected_token": result["corrected_token"],
        })

        # Stop if we got a sentence-ending token
        if context.rstrip().endswith((".", "!", "?")):
            if step >= 3:
                break

    accept_rate = (
        round(total_accepted / (total_accepted + total_rejected) * 100)
        if (total_accepted + total_rejected) > 0
        else 0
    )

    return {
        "steps":          steps,
        "output":         context.strip(),
        "total_accepted": total_accepted,
        "total_rejected": total_rejected,
        "accept_rate":    accept_rate,
        "total_tokens":   total_accepted + total_rejected,
    }