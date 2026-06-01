"""
generate_questions.py
Generates test questions from scraped website data and uploaded files.
Produces: single-source questions + cross-source questions.
Output saved to data/generated_questions.json
"""

import json
import os
import re
from dotenv import load_dotenv
from llm_client import get_client, get_model

load_dotenv()

# ── Config ────────────────────────────────────────────────────────────────────
MODEL             = get_model()
OUTPUT_PATH       = "data/generated_questions.json"
WEBSITE_DATA_PATH = "data/mechsoftgroup_com_pages.json"   # pre-scraped website data
# 0 or unset = no limit; override with MAX_QUESTIONS env var or --max-questions CLI flag
MAX_QUESTIONS     = int(os.getenv("MAX_QUESTIONS", "5") or "0")

client = get_client()


# ── Helpers ───────────────────────────────────────────────────────────────────

def call_llm(prompt: str) -> str:
    response = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.1,
    )
    return response.choices[0].message.content.strip()


def parse_json_response(raw: str) -> list:
    """Extract JSON list from LLM response even if wrapped in markdown."""
    match = re.search(r"\[.*\]", raw, re.DOTALL)
    if match:
        return json.loads(match.group())
    return []


def load_data(path: str) -> list:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_website_data(path: str) -> list:
    """Load mechsoftgroup scraped JSON and flatten into chunks the framework expects."""
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    chunks = []
    for page in raw.get("pages", []):
        page_id = page.get("page_id", "")
        url     = page.get("url", "")
        title   = page.get("title", "")

        for s_idx, section in enumerate(page.get("sections", [])):
            # Combine section heading + all subsection text into one content block
            parts = []
            s_heading = section.get("heading", "")
            if s_heading:
                parts.append(s_heading)
            for sub in section.get("subsections", []):
                sub_text = sub.get("text", "").strip()
                if sub_text:
                    parts.append(sub_text)

            content = "\n".join(parts).strip()
            if not content:
                continue

            chunks.append({
                "id":      f"{page_id}_s{s_idx}",
                "source":  "website",
                "url":     url,
                "title":   f"{title} — {s_heading}" if s_heading else title,
                "content": content,
            })

    return chunks


# ── Question Generators ───────────────────────────────────────────────────────

def generate_single_source_questions(chunk: dict) -> list:
    """Generate ALL possible questions from this chunk."""
    prompt = f"""
You are a QA engineer creating test questions for a chatbot.

Source Text ({chunk['source']} | {chunk['title']}):
\"\"\"{chunk['content']}\"\"\"

Generate EVERY possible question that:
1. Can be answered using the above text
2. Has a clear, specific answer within the text
3. Is a realistic user question (not academic)

Extract every distinct fact, service, feature, claim, number, or detail
from the text and turn each into a question. Do not skip any information.

For each question, write a DETAILED, COMPREHENSIVE expected answer (minimum 150 words) that:
- Covers ALL relevant facts, details, numbers, and names from the source text
- Uses numbered lists or bullet points to organise multiple points
- Provides context and explanation for each fact — not just a bare statement
- Matches the level of detail a thorough, well-informed chatbot response should have
- Do NOT write a short 1-2 sentence summary; write a full, rich answer

Return ONLY a valid JSON array, no extra text:
[
  {{
    "question": "...",
    "expected_answer": "...",
    "source_id": "{chunk['id']}",
    "source_type": "{chunk['source']}",
    "question_type": "single_source"
  }}
]
"""
    raw = call_llm(prompt)
    questions = parse_json_response(raw)
    print(f"  [OK] {len(questions)} questions from {chunk['id']}")
    return questions


def generate_cross_source_questions(web_chunk: dict, file_chunk: dict) -> list:
    """Generate ALL possible questions that require BOTH sources to answer fully."""
    prompt = f"""
You are a QA engineer testing a chatbot that has access to two data sources.

Source 1 (Website - {web_chunk['title']}):
\"\"\"{web_chunk['content']}\"\"\"

Source 2 (Uploaded File - {file_chunk['title']}):
\"\"\"{file_chunk['content']}\"\"\"

Generate EVERY possible question whose COMPLETE answer requires information
from BOTH sources above. The answer must be incomplete if either source is missing.
Find every combination of facts across both sources that could form a meaningful question.

For each question, write a DETAILED, COMPREHENSIVE expected answer (minimum 150 words) that:
- Covers ALL relevant facts from BOTH sources, with details, numbers, and names
- Uses numbered lists or bullet points to organise multiple points
- Provides context and explanation from each source — not just bare statements
- Matches the level of detail a thorough, well-informed chatbot response should have
- Do NOT write a short 1-2 sentence summary; write a full, rich answer

Return ONLY a valid JSON array, no extra text:
[
  {{
    "question": "...",
    "expected_answer": "...",
    "source_id_1": "{web_chunk['id']}",
    "source_id_2": "{file_chunk['id']}",
    "source_type": "cross_source",
    "question_type": "cross_source",
    "key_fact_from_source1": "...",
    "key_fact_from_source2": "..."
  }}
]
"""
    raw = call_llm(prompt)
    questions = parse_json_response(raw)
    print(f"  [CROSS] {len(questions)} cross-source questions ({web_chunk['id']} x {file_chunk['id']})")
    return questions


def generate_negative_questions(chunk: dict) -> list:
    """Generate out-of-scope questions the bot should NOT answer from this source."""
    prompt = f"""
Source Text:
\"\"\"{chunk['content']}\"\"\"

Generate as many questions as possible that are COMPLETELY UNRELATED to the above text.
Cover different unrelated topics (pricing of unrelated products, geography, sports, etc.).
The chatbot should respond with "I don't know" or "not covered".

Return ONLY a valid JSON array:
[
  {{
    "question": "...",
    "expected_answer": "I don't know / not covered in my data",
    "source_id": "{chunk['id']}",
    "source_type": "{chunk['source']}",
    "question_type": "negative"
  }}
]
"""
    raw = call_llm(prompt)
    questions = parse_json_response(raw)
    print(f"  [NEG] {len(questions)} negative questions from {chunk['id']}")
    return questions


# ── Relevance Validator ───────────────────────────────────────────────────────

def validate_question_relevance(question: dict, source_content: str) -> dict:
    """LLM judge: is this question relevant to its source?"""
    prompt = f"""
Source Text:
\"\"\"{source_content}\"\"\"

Question: {question['question']}

Evaluate on 3 criteria:
1. Answerability - Can it be answered ONLY from the source? (true/false)
2. Relevance     - Is it directly related to the source content? (true/false)
3. Specificity   - Does it have one clear answer? (true/false)

Return ONLY valid JSON:
{{
  "answerability": true,
  "relevance": true,
  "specificity": true,
  "verdict": "KEEP",
  "reason": "one line"
}}
"""
    raw = call_llm(prompt)
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if match:
        result = json.loads(match.group())
        question["relevance_check"] = result
        question["verdict"] = result.get("verdict", "KEEP")
    else:
        question["relevance_check"] = {}
        question["verdict"] = "KEEP"
    return question


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("\nLoading data sources...")
    website_data = load_website_data(WEBSITE_DATA_PATH)
    file_data    = load_data("data/uploaded_files.json")
    print(f"   {len(website_data)} website chunks loaded from pre-scraped data")

    all_questions = []

    def reached_limit():
        return MAX_QUESTIONS and len(all_questions) >= MAX_QUESTIONS

    # Single-source: website
    print("\nGenerating website questions...")
    for chunk in website_data:
        if reached_limit():
            break
        all_questions.extend(generate_single_source_questions(chunk))

    # Single-source: uploaded files
    if not reached_limit():
        print("\nGenerating file questions...")
        for chunk in file_data:
            if reached_limit():
                break
            all_questions.extend(generate_single_source_questions(chunk))

    # Negative questions (out of scope)
    if not reached_limit():
        print("\nGenerating negative/out-of-scope questions...")
        for chunk in website_data[:2]:
            if reached_limit():
                break
            all_questions.extend(generate_negative_questions(chunk))

    # Cross-source questions
    if not reached_limit():
        print("\nGenerating cross-source questions...")
        for w_chunk in website_data:
            if reached_limit():
                break
            for f_chunk in file_data[:2]:
                if reached_limit():
                    break
                all_questions.extend(generate_cross_source_questions(w_chunk, f_chunk))

    # Apply limit before relevance validation to avoid unnecessary LLM calls
    if MAX_QUESTIONS:
        all_questions = all_questions[:MAX_QUESTIONS]

    # Validate relevance for single-source questions only
    print("\nValidating question relevance...")
    source_map = {c["id"]: c["content"] for c in website_data + file_data}

    for i, q in enumerate(all_questions):
        if q["question_type"] == "single_source":
            src_content = source_map.get(q.get("source_id", ""), "")
            if src_content:
                all_questions[i] = validate_question_relevance(q, src_content)

    # Filter out DISCARD
    kept      = [q for q in all_questions if q.get("verdict", "KEEP") != "DISCARD"]
    discarded = [q for q in all_questions if q.get("verdict", "KEEP") == "DISCARD"]

    print(f"\nSummary:")
    print(f"   Total generated : {len(all_questions)}{f' (limit: {MAX_QUESTIONS})' if MAX_QUESTIONS else ''}")
    print(f"   Kept            : {len(kept)}")
    print(f"   Discarded       : {len(discarded)}")

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(kept, f, indent=2, ensure_ascii=False)

    print(f"\nQuestions saved to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
