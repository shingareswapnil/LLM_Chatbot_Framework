"""
generate_expected_answer.py

Drop-in replacement for your single-chunk expected answer generation.
Feeds ALL chunks to the LLM, lets it pick relevant ones, then generates
a comprehensive expected answer from those relevant chunks only.

Usage in validate_answers.py:
    from generate_expected_answer import generate_expected_answer
    expected = generate_expected_answer(question, all_chunks)
"""

import json
import re
import openai
from llm_client import get_client, get_model, call_with_retry


# ── helpers ──────────────────────────────────────────────────────────────────

def extract_all_chunks(json_path: str) -> list[dict]:
    """
    Load mechsoftgroup_com_pages.json and flatten every section +
    subsection into a list of chunk dicts:
        {
            "chunk_id":  "p001_s0_sub1",
            "page_id":   "mechsoftgroup_com_p001",
            "url":       "https://...",
            "page_title":"...",
            "heading":   "Startup Tech Mentoring",
            "text":      "..."
        }
    """
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    chunks = []
    for page in data.get("pages", []):
        page_id    = page.get("page_id", "")
        url        = page.get("url", "")
        page_title = page.get("title", "")

        for s_idx, section in enumerate(page.get("sections", [])):
            # top-level section text
            s_text = (section.get("text") or "").strip()
            if s_text:
                chunks.append({
                    "chunk_id":   f"{page_id}_s{s_idx}",
                    "page_id":    page_id,
                    "url":        url,
                    "page_title": page_title,
                    "heading":    section.get("heading", ""),
                    "text":       s_text,
                })

            # subsections
            for sub_idx, sub in enumerate(section.get("subsections", [])):
                sub_text = (sub.get("text") or "").strip()
                if sub_text:
                    chunks.append({
                        "chunk_id":   f"{page_id}_s{s_idx}_sub{sub_idx}",
                        "page_id":    page_id,
                        "url":        url,
                        "page_title": page_title,
                        "heading":    sub.get("heading", ""),
                        "text":       sub_text,
                    })

    return chunks


def build_chunk_index(chunks: list[dict]) -> str:
    """
    Build a compact index string:
        chunk_id | heading | first 120 chars of text
    Used in Step 1 so the LLM can select relevant chunk_ids cheaply.
    """
    lines = []
    for c in chunks:
        preview = c["text"][:120].replace("\n", " ")
        lines.append(f'{c["chunk_id"]} | {c["heading"]} | {preview}')
    return "\n".join(lines)


# ── main function ─────────────────────────────────────────────────────────────

def generate_expected_answer(
    question: str,
    chunks: list[dict],
    client: openai.OpenAI = None,
    model: str = None,
) -> str:
    """
    Two-step process:
      Step 1 — LLM selects relevant chunk_ids from the index
      Step 2 — LLM generates a comprehensive expected answer
                from the full text of those chunks
    """
    if client is None:
        client = get_client()
    if model is None:
        model = get_model(strong=True)

    # ── STEP 1: select relevant chunks ───────────────────────────────────────
    chunk_index = build_chunk_index(chunks)
    # Cap index to ~6 000 tokens so the selection prompt stays under model limits
    if len(chunk_index) > 24_000:
        chunk_index = chunk_index[:24_000] + "\n...[index truncated]"

    selection_prompt = f"""You are a relevance filter. Given a question and an index of content chunks, return the chunk_ids that contain information relevant to answering the question.

Question: {question}

Chunk index (format: chunk_id | heading | text preview):
{chunk_index}

Rules:
- Select ALL chunks that are relevant to the question, even partially
- Do NOT select chunks that are completely unrelated
- Return ONLY a JSON array of chunk_ids, nothing else
- Example: ["p001_s0_sub1", "p001_s1", "p003_s2_sub0"]
"""

    selection_response = call_with_retry(
        client, model=model,
        messages=[{"role": "user", "content": selection_prompt}],
        temperature=0, max_tokens=500,
    )

    raw = selection_response.choices[0].message.content.strip()
    raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()

    # safely parse chunk_ids
    try:
        # strip markdown fences if present
        raw_clean = raw.replace("```json", "").replace("```", "").strip()
        selected_ids = json.loads(raw_clean)
        if not isinstance(selected_ids, list):
            selected_ids = []
    except Exception:
        selected_ids = []

    # ── STEP 2: generate expected answer from selected chunks ─────────────────
    # look up full text of selected chunks
    id_to_chunk = {c["chunk_id"]: c for c in chunks}
    selected_chunks = [id_to_chunk[cid] for cid in selected_ids if cid in id_to_chunk]

    # fallback: if nothing selected, use all chunks (shouldn't happen often)
    if not selected_chunks:
        selected_chunks = chunks

    # build context string
    context_parts = []
    for c in selected_chunks:
        context_parts.append(
            f"[Source: {c['page_title']} | {c['heading']}]\n{c['text']}"
        )
    context = "\n\n---\n\n".join(context_parts)
    # Cap context to ~5 000 tokens so the generation prompt stays under model limits
    if len(context) > 20_000:
        context = context[:20_000] + "\n...[context truncated]"

    generation_prompt = f"""You are a knowledge base expert. Using ONLY the source content provided below, write a comprehensive and accurate expected answer to the question.

Rules:
- Use ONLY information from the provided source content — do not add outside knowledge
- Cover ALL relevant points from the sources
- Be specific — include key details, examples, and differentiators mentioned in the sources
- Write in clear, structured prose or bullet points
- Do not mention "source" or "chunk" in your answer — write as a direct answer

Question: {question}

Source content:
{context}

Expected Answer:"""

    generation_response = call_with_retry(
        client, model=model,
        messages=[{"role": "user", "content": generation_prompt}],
        temperature=0, max_tokens=1000,
    )

    return generation_response.choices[0].message.content.strip()


# ── integration example ───────────────────────────────────────────────────────

if __name__ == "__main__":
    """
    Example showing how to integrate into your existing validate_answers.py

    BEFORE (single chunk):
        expected = generate_from_chunk(question, single_chunk_text)

    AFTER (all chunks):
        from generate_expected_answer import extract_all_chunks, generate_expected_answer
        all_chunks = extract_all_chunks("mechsoftgroup_com_pages.json")
        expected = generate_expected_answer(question, all_chunks)

    Since extract_all_chunks is slow to reload each time,
    load it ONCE at the top of validate_answers.py:
        ALL_CHUNKS = extract_all_chunks("mechsoftgroup_com_pages.json")

    Then call per question:
        expected = generate_expected_answer(question, ALL_CHUNKS)
    """

    import os
    client = openai.OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

    # load chunks once
    all_chunks = extract_all_chunks("mechsoftgroup_com_pages.json")
    print(f"Total chunks loaded: {len(all_chunks)}")

    # test question
    question = "How does Mechsoft support startups with their technology needs?"
    print(f"\nQuestion: {question}")
    print("\nGenerating expected answer from all chunks...\n")

    answer = generate_expected_answer(question, all_chunks, client=client)
    print("Expected Answer:")
    print(answer)
