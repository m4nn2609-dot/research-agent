"""Google Gemini backend: generate_content_stream with Grounding with Google Search."""

from __future__ import annotations

import re
from typing import Iterator

from google import genai
from google.genai import errors, types

from prompt import SYSTEM_PROMPT, user_message

_SKIP = ("tts", "image", "embedding", "live", "audio", "robotics", "computer-use", "native", "aqa", "learnlm", "gemma")


def _version(model_id: str) -> tuple:
    """gemini-3.6-flash -> (3, 6); used to put the newest models first."""
    m = re.search(r"gemini-(\d+)(?:\.(\d+))?", model_id)
    return (int(m.group(1)), int(m.group(2) or 0)) if m else (0, 0)


def list_models(api_key: str) -> tuple[list[dict], str]:
    client = genai.Client(api_key=api_key)
    models = []
    for m in client.models.list():
        mid = (m.name or "").removeprefix("models/")
        actions = m.supported_actions or []
        if "gemini" in mid and "generateContent" in actions and not any(s in mid for s in _SKIP):
            models.append({"id": mid, "label": m.display_name or mid})
    models.sort(key=lambda m: (_version(m["id"]), "preview" not in m["id"], "exp" not in m["id"]), reverse=True)
    # Default: newest stable "pro", else newest stable "flash" (not lite), else whatever is first.
    def pick(word):
        return next((m["id"] for m in models if word in m["id"] and "lite" not in m["id"]
                     and "preview" not in m["id"] and "exp" not in m["id"]), None)
    default = pick("pro") or pick("flash") or (models[0]["id"] if models else "")
    return models, default


def run(question: str, depth: str, api_key: str, model: str | None = None) -> Iterator[dict]:
    client = genai.Client(api_key=api_key)
    if not model:
        _, model = list_models(api_key)
    usage = {"input_tokens": 0, "output_tokens": 0, "web_searches": 0, "web_fetches": 0}
    seen_queries: set[str] = set()
    seen_sources: set[str] = set()
    writing = False

    try:
        yield {"type": "status", "text": "Searching and thinking..."}
        stream = client.models.generate_content_stream(
            model=model,
            contents=user_message(question),
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                tools=[types.Tool(google_search=types.GoogleSearch())],
            ),
        )
        finish = None
        for chunk in stream:
            if chunk.usage_metadata:
                um = chunk.usage_metadata
                usage["input_tokens"] = um.prompt_token_count or 0
                usage["output_tokens"] = (um.candidates_token_count or 0) + (um.thoughts_token_count or 0)

            for cand in chunk.candidates or []:
                if cand.finish_reason:
                    finish = cand.finish_reason
                gm = cand.grounding_metadata
                if gm:
                    for q in gm.web_search_queries or []:
                        if q not in seen_queries:
                            seen_queries.add(q)
                            usage["web_searches"] += 1
                            yield {"type": "search", "query": q}
                    new = []
                    for gc in gm.grounding_chunks or []:
                        web = gc.web
                        if web and web.uri and web.uri not in seen_sources:
                            seen_sources.add(web.uri)
                            new.append({"url": web.uri, "title": web.title or web.uri})
                    if new:
                        yield {"type": "sources", "sources": new}

                for part in (cand.content.parts if cand.content and cand.content.parts else []):
                    if part.text and not part.thought:
                        if not writing:
                            writing = True
                            yield {"type": "status", "text": "Writing..."}
                        yield {"type": "text", "text": part.text}

        reason = getattr(finish, "name", str(finish or ""))
        if reason in ("SAFETY", "PROHIBITED_CONTENT", "BLOCKLIST", "SPII", "RECITATION"):
            yield {"type": "error", "text": f"Gemini stopped the answer ({reason.lower()})."}
            return
        if reason == "MAX_TOKENS":
            yield {"type": "status", "text": "Report hit the length limit and was cut off."}
        yield {"type": "done", "usage": usage, "model": model}

    except errors.APIError as e:
        code = getattr(e, "code", None)
        msg = getattr(e, "message", None) or str(e)
        if code in (400, 401, 403) and "key" in msg.lower():
            yield {"type": "error", "text": "That Gemini API key was rejected. Check it and try again."}
        elif code == 404:
            yield {"type": "error", "text": f"Model {model} isn't available for this key."}
        elif code == 429:
            yield {"type": "error", "text": "Gemini rate limit or quota reached. Wait a bit or check your plan."}
        else:
            yield {"type": "error", "text": f"Gemini API error ({code}): {msg}"}
