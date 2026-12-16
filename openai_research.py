"""OpenAI backend: Responses API with the built-in web_search tool, streamed."""

from __future__ import annotations

import re
from typing import Iterator

import openai

from prompt import SYSTEM_PROMPT, user_message

# Model families that aren't general chat/reasoning models, so they're hidden from the picker.
_SKIP = ("audio", "realtime", "tts", "transcribe", "image", "embedding", "search-preview",
         "moderation", "instruct", "dall-e", "whisper", "babbage", "davinci", "codex", "computer-use")


def _get(obj, name, default=None):
    """Read a field from either an SDK object or a plain dict."""
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def list_models(api_key: str) -> tuple[list[dict], str]:
    client = openai.OpenAI(api_key=api_key)
    raw = [m for m in client.models.list()
           if re.match(r"^(gpt-|o\d)", m.id) and not any(s in m.id for s in _SKIP)]
    raw.sort(key=lambda m: getattr(m, "created", 0) or 0, reverse=True)
    models = [{"id": m.id, "label": m.id} for m in raw]
    # Default: the newest full-size model (skip mini/nano/dated snapshots/chat aliases).
    default = next((m["id"] for m in models
                    if not re.search(r"mini|nano|chat-latest|\d{4}-\d{2}-\d{2}", m["id"])),
                   models[0]["id"] if models else "")
    return models, default


def run(question: str, depth: str, api_key: str, model: str | None = None) -> Iterator[dict]:
    client = openai.OpenAI(api_key=api_key)
    if not model:
        _, model = list_models(api_key)
    usage = {"input_tokens": 0, "output_tokens": 0, "web_searches": 0, "web_fetches": 0}
    seen_sources: set[str] = set()

    def stream_once(with_reasoning: bool):
        params = dict(model=model, instructions=SYSTEM_PROMPT, input=user_message(question),
                      tools=[{"type": "web_search"}], stream=True)
        if with_reasoning:
            params["reasoning"] = {"effort": depth}
        return client.responses.create(**params)

    try:
        try:
            events = stream_once(with_reasoning=True)
        except openai.BadRequestError as e:
            # Non-reasoning models (or ones without this effort level) reject `reasoning`.
            if "reasoning" not in str(e).lower() and "effort" not in str(e).lower():
                raise
            events = stream_once(with_reasoning=False)

        writing = False
        for ev in events:
            t = ev.type
            if t == "response.output_text.delta":
                if not writing:
                    writing = True
                    yield {"type": "status", "text": "Writing..."}
                yield {"type": "text", "text": ev.delta}

            elif t == "response.output_item.added":
                kind = _get(ev.item, "type")
                if kind == "reasoning":
                    yield {"type": "status", "text": "Thinking..."}
                elif kind == "web_search_call":
                    yield {"type": "status", "text": "Searching the web..."}

            elif t == "response.output_item.done" and _get(ev.item, "type") == "web_search_call":
                action = _get(ev.item, "action")
                atype = _get(action, "type")
                if atype == "search":
                    queries = _get(action, "queries") or ([_get(action, "query")] if _get(action, "query") else [])
                    for q in queries:
                        usage["web_searches"] += 1
                        yield {"type": "search", "query": q}
                    found = _get(action, "sources") or []
                    if found:
                        yield {"type": "results", "count": len(found)}
                elif atype == "open_page" and _get(action, "url"):
                    usage["web_fetches"] += 1
                    yield {"type": "fetch", "url": _get(action, "url")}

            elif t == "response.output_text.annotation.added":
                ann = ev.annotation
                url = _get(ann, "url")
                if _get(ann, "type") == "url_citation" and url and url not in seen_sources:
                    seen_sources.add(url)
                    yield {"type": "sources", "sources": [{"url": url, "title": _get(ann, "title") or url}]}

            elif t == "response.completed":
                u = _get(ev.response, "usage")
                usage["input_tokens"] = _get(u, "input_tokens", 0) or 0
                usage["output_tokens"] = _get(u, "output_tokens", 0) or 0
                if _get(ev.response, "status") == "incomplete":
                    yield {"type": "status", "text": "Report was cut off before finishing."}
                yield {"type": "done", "usage": usage, "model": _get(ev.response, "model", model)}
                return

            elif t in ("response.failed", "response.incomplete"):
                err = _get(ev.response, "error") or _get(ev.response, "incomplete_details")
                yield {"type": "error", "text": f"OpenAI stopped the run: {_get(err, 'message') or _get(err, 'reason') or t}"}
                return

            elif t == "error":
                yield {"type": "error", "text": f"OpenAI error: {_get(ev, 'message') or 'unknown'}"}
                return

        yield {"type": "error", "text": "The OpenAI stream ended unexpectedly."}

    except openai.AuthenticationError:
        yield {"type": "error", "text": "That OpenAI API key was rejected. Check it and try again."}
    except openai.PermissionDeniedError as e:
        yield {"type": "error", "text": f"Permission denied: {e.message}"}
    except openai.NotFoundError:
        yield {"type": "error", "text": f"Model {model} isn't available for this key."}
    except openai.RateLimitError:
        yield {"type": "error", "text": "OpenAI rate limit or out of credits. Check your billing and try again."}
    except openai.BadRequestError as e:
        yield {"type": "error", "text": f"Bad request ({model} may not support web search): {e.message}"}
    except openai.APIStatusError as e:
        yield {"type": "error", "text": f"OpenAI API error ({e.status_code}): {e.message}"}
    except openai.APIConnectionError:
        yield {"type": "error", "text": "Network error: couldn't reach the OpenAI API."}
