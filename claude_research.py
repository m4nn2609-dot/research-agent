"""Claude backend: server-side web_search + web_fetch, streamed, resuming on pause_turn."""

from __future__ import annotations

import re
from typing import Iterator

import anthropic

from prompt import SYSTEM_PROMPT, user_message

DEFAULT_MODEL = "claude-opus-5-5"
MAX_RESUMES = 6  # cap on pause_turn continuations so a run can't loop forever

TOOLS = [
    {"type": "web_search_20260318", "name": "web_search", "max_uses": 8},
    {"type": "web_fetch_20260318", "name": "web_fetch", "max_uses": 6},
]

# Models that accept server-side refusal fallbacks ("fallbacks": "default").
_FALLBACK_MODELS = ("claude-fable-5-2", "claude-fable-5-1", "claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5")


def _generation(model_id: str) -> tuple[int, int]:
    """claude-opus-4-6 -> (4, 6); claude-sonnet-5 -> (5, 0); claude-3-5-haiku-... -> (3, 5)."""
    m = re.match(r"claude-(?:[a-z]+-)?(\d+)(?:-(\d{1,2}))?(?:-|$)", model_id)
    if not m:
        return (0, 0)
    return int(m.group(1)), int(m.group(2) or 0)


def list_models(api_key: str) -> tuple[list[dict], str]:
    """Models this key can use that support adaptive thinking + the current web tools (4.6+)."""
    client = anthropic.Anthropic(api_key=api_key)
    models = [
        {"id": m.id, "label": getattr(m, "display_name", None) or m.id}
        for m in client.models.list()
        if _generation(m.id) >= (4, 6)
    ]
    ids = [m["id"] for m in models]
    default = DEFAULT_MODEL if DEFAULT_MODEL in ids else (ids[0] if ids else DEFAULT_MODEL)
    return models, default


def _block_input(block) -> dict:
    data = getattr(block, "input", None)
    return data if isinstance(data, dict) else {}


def run(question: str, depth: str, api_key: str, model: str | None = None) -> Iterator[dict]:
    model = model or DEFAULT_MODEL
    if depth == "xhigh" and _generation(model) <= (4, 6):
        depth = "high"  # xhigh arrived with Opus 4.7
    client = anthropic.Anthropic(api_key=api_key)

    messages: list = [{"role": "user", "content": user_message(question)}]
    sources: dict[str, str] = {}
    usage = {"input_tokens": 0, "output_tokens": 0, "web_searches": 0, "web_fetches": 0}

    extra = {}
    if model.startswith(_FALLBACK_MODELS):
        # If a safety classifier declines, the API retries on a fallback model.
        extra = {"betas": ["server-side-fallback-2026-07-01"], "fallbacks": "default"}

    try:
        for _ in range(MAX_RESUMES + 1):
            with client.beta.messages.stream(
                model=model,
                max_tokens=64000,
                system=SYSTEM_PROMPT,
                messages=messages,
                tools=TOOLS,
                thinking={"type": "adaptive"},
                output_config={"effort": depth},
                **extra,
            ) as stream:
                for event in stream:
                    if event.type == "content_block_start":
                        kind = event.content_block.type
                        if kind == "thinking":
                            yield {"type": "status", "text": "Thinking..."}
                        elif kind == "text":
                            yield {"type": "status", "text": "Writing..."}

                    elif event.type == "content_block_delta":
                        if event.delta.type == "text_delta":
                            yield {"type": "text", "text": event.delta.text}

                    elif event.type == "content_block_stop":
                        block = stream.current_message_snapshot.content[event.index]
                        kind = block.type
                        if kind == "server_tool_use":
                            args = _block_input(block)
                            if block.name == "web_search" and args.get("query"):
                                yield {"type": "search", "query": args["query"]}
                            elif block.name == "web_fetch" and args.get("url"):
                                yield {"type": "fetch", "url": args["url"]}
                        elif kind == "web_search_tool_result":
                            if isinstance(block.content, list):  # success = list, error = object
                                yield {"type": "results", "count": len(block.content)}
                        elif kind == "text":
                            new = []
                            for c in getattr(block, "citations", None) or []:
                                url = getattr(c, "url", None)
                                if url and url not in sources:
                                    sources[url] = getattr(c, "title", None) or url
                                    new.append({"url": url, "title": sources[url]})
                            if new:
                                yield {"type": "sources", "sources": new}

                response = stream.get_final_message()

            u = response.usage
            usage["input_tokens"] += u.input_tokens or 0
            usage["output_tokens"] += u.output_tokens or 0
            stu = getattr(u, "server_tool_use", None)
            if stu is not None:
                usage["web_searches"] += getattr(stu, "web_search_requests", 0) or 0
                usage["web_fetches"] += getattr(stu, "web_fetch_requests", 0) or 0

            if response.stop_reason == "pause_turn":
                messages.append({"role": "assistant", "content": response.content})
                yield {"type": "status", "text": "Still researching..."}
                continue
            if response.stop_reason == "refusal":
                category = getattr(response.stop_details, "category", None)
                yield {"type": "error", "text": f"Claude declined this request (category: {category or 'unspecified'})."}
                return
            if response.stop_reason == "max_tokens":
                yield {"type": "status", "text": "Report hit the length limit and was cut off."}
            yield {"type": "done", "usage": usage, "model": response.model}
            return

        yield {"type": "error", "text": "Gave up: the research turn kept pausing."}

    except anthropic.AuthenticationError:
        yield {"type": "error", "text": "That Claude API key was rejected. Check it and try again."}
    except anthropic.PermissionDeniedError as e:
        yield {"type": "error", "text": f"Permission denied (web search may be disabled for your org): {e.message}"}
    except anthropic.NotFoundError:
        yield {"type": "error", "text": f"Model {model} isn't available for this key."}
    except anthropic.RateLimitError:
        yield {"type": "error", "text": "Rate limited even after retries. Wait a bit and try again."}
    except anthropic.BadRequestError as e:
        yield {"type": "error", "text": f"Bad request: {e.message}"}
    except anthropic.APIStatusError as e:
        yield {"type": "error", "text": f"Claude API error ({e.status_code}): {e.message}"}
    except anthropic.APIConnectionError:
        yield {"type": "error", "text": "Network error: couldn't reach the Claude API."}
