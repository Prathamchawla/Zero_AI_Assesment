"""
Article Rectification System
"""
import json
from dotenv import load_dotenv
from litellm import completion
import os

load_dotenv()

def strip_annotations(content : str) -> str:
    """Remove the error annotation block from the ai-generated articles."""

    markers = ["**Error Annotations:**", "## Error Annotations:", "Error Annotations:"]
    for marker in markers:
        idx = content.find(marker)
        if idx != -1:
            return content[:idx].strip()

    return content.strip()

def extract_json_edits(response_text: str) -> list:
    """Exracts the JSON array of edits from the LLM."""

    text = response_text.strip()

    #Strip markdown code if LLM add them
    if text.startswith("```json"):
        text = text[7:]
    elif text.startswith("```"):
        text = text[3:]
    if text.endswith("```"):
        text = text[:-3]

    text = text.strip()

    try:
        edits = json.loads(text)

        if isinstance(edits , list):
            return edits

        return []
    except json.JSONDecodeError:
        return []

def run(ai_generated_content: str , source_content: str) -> str:
    """Rectify an ai generated article."""

    clean_ai_content = strip_annotations(ai_generated_content)

    system_prompt = """You are a surgical fact-checking editor.
    TASK: Compare the AI-GENERATED ARTICLE against the SOURCE ARTICLE (ground truth).
    Identify ALL factual errors, hallucinations, and inaccuracies in the AI article.
    The source article is the single source of truth.
    OUTPUT FORMAT: Return ONLY a valid JSON array of edits. Each edit must be:
    {
    "find": "<exact substring from the AI article that contains the error>",
    "replace": "<corrected substring using facts from the source article>"
    }
    CRITICAL RULES:
    1. "find" must be an EXACT character-for-character substring from the AI article.
    2. "replace" must fix ONLY the factual error — preserve the surrounding phrasing.
    3. If a sentence has multiple intertwined errors, use the full sentence as "find".
    4. Do NOT change style, tone, word choice, or structure beyond what's needed to fix facts.
    5. Do NOT add new information not present in the AI article's structure.
    6. If there are zero errors, return an empty array: []
    7. Output ONLY the JSON array — no markdown, no explanation, no code blocks."""

    user_prompt = f"""SOURCE ARTICLE:
    ----------------
    {source_content}
    ----------------
    AI-GENERATED ARTICLE:
    ----------------
    {clean_ai_content}
    ----------------"""

    model_name = os.getenv("LLM_MODEL_NAME")
    api_key = os.getenv("LLM_API_KEY")
    api_base = os.getenv("LLM_API_BASE")

    max_retries = 4
    edits = []

    for attempt in range(max_retries + 1):
        try:
            response  = completion(
                model=model_name,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                api_key=api_key,
                api_base=api_base,
                temperature=0.0
            )

            response_text = response.choices[0].message.content
            edits = extract_json_edits(response_text)
            print(edits)
            break

        except Exception as e:
            if "429" in str(e) or "ratelimit" in str(e).lower() or "rate_limit" in str(e).lower():
                import time
                print(f"[Rectification_System] Rate limit hit, sleeping for 45s...")
                time.sleep(45)
            if attempt == max_retries:
                print(f"[Rectification_System] LLM call failed after {max_retries} , {str(e)}")
            continue

    rectified_content = clean_ai_content

    edits.sort(key=lambda x: len(x.get("find", "")), reverse=True)

    for edit in edits:
        find_str = edit.get("find", "")
        replace_str = edit.get("replace", "")

        if find_str and find_str in rectified_content:
            rectified_content = rectified_content.replace(find_str , replace_str)
        elif find_str:
            print(f"[Rectification_System] Could not find '{find_str}' in the text")
    
    return rectified_content




