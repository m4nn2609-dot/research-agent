"""
Research agent: works with a Claude, OpenAI, or Google Gemini API key.

The provider is detected from how the key starts. Each provider's own built-in web
search does the searching, so there's no scraper here. run_research() yields simple
dict events the web UI (or the CLI below) renders:
  {"type": "status",  "text": "..."}            - what the agent is doing
  {"type": "search",  "query": "..."}           - a web search it ran
  {"type": "fetch",   "url": "..."}             - a page it opened
  {"type": "results", "count": N}               - search results came back
  {"type": "text",    "text": "..."}            - a chunk of the report
  {"type": "sources", "sources": [{url,title}]} - cited sources
  {"type": "done",    "usage": {...}, "model": "..."}
  {"type": "error",   "text": "..."}
"""

from __future__ import annotations

from typing import Iterator

PROVIDERS = {
    "anthropic": {"name": "Claude", "module": "claude_research"},
    "openai": {"name": "OpenAI", "module": "openai_research"},
    "gemini": {"name": "Gemini", "module": "gemini_research"},
}

KEY_HELP = "Use a Claude (sk-ant-...), OpenAI (sk-...) or Google Gemini (AIza...) API key."


def detect_provider(api_key: str) -> str | None:
    key = (api_key or "").strip()
    if key.startswith("sk-ant-"):
        return "anthropic"
    if key.startswith("AIza"):
        return "gemini"
    if key.startswith("sk-"):
        return "openai"
    return None


def _backend(provider: str):
    import importlib

    return importlib.import_module(PROVIDERS[provider]["module"])


def list_models(api_key: str) -> dict:
    """{"provider", "provider_name", "models": [{id, label}], "default"} or {"error"}."""
    provider = detect_provider(api_key)
    if not provider:
        return {"error": "Didn't recognise that key. " + KEY_HELP}
    name = PROVIDERS[provider]["name"]
    try:
        models, default = _backend(provider).list_models(api_key.strip())
    except Exception as e:  # each SDK has its own error types; the message is what matters here
        text = str(e)
        if any(w in text.lower() for w in ("401", "invalid", "api key", "unauthorized", "authentication")):
            return {"error": f"That {name} key was rejected. Check it and try again."}
        return {"error": f"Couldn't list {name} models: {text[:300]}"}
    if not models:
        return {"error": f"This {name} key has no models that can do web research."}
    return {"provider": provider, "provider_name": name, "models": models, "default": default}


def run_research(question: str, depth: str = "high", api_key: str | None = None,
                 model: str | None = None) -> Iterator[dict]:
    question = (question or "").strip()
    if not question:
        yield {"type": "error", "text": "Ask a question first."}
        return
    if depth not in {"medium", "high", "xhigh"}:
        depth = "high"
    provider = detect_provider(api_key or "")
    if not provider:
        yield {"type": "error", "text": "Didn't recognise that key. " + KEY_HELP}
        return

    yield {"type": "status", "text": f"Planning the research ({PROVIDERS[provider]['name']})..."}
    try:
        yield from _backend(provider).run(question, depth, api_key.strip(), model or None)
    except Exception as e:  # keep the UI stream alive whatever happens
        yield {"type": "error", "text": f"{type(e).__name__}: {e}"}


if __name__ == "__main__":
    # Quick CLI: set RESEARCH_API_KEY (any supported provider), then
    #   python research_agent.py "your question"
    import os
    import sys

    key = os.environ.get("RESEARCH_API_KEY") or os.environ.get("ANTHROPIC_API_KEY", "")
    q = " ".join(sys.argv[1:]) or input("Research question: ")
    for ev in run_research(q, api_key=key):
        t = ev["type"]
        if t == "text":
            print(ev["text"], end="", flush=True)
        elif t == "search":
            print(f"\n[search] {ev['query']}", flush=True)
        elif t == "fetch":
            print(f"\n[read] {ev['url']}", flush=True)
        elif t == "sources":
            for s in ev["sources"]:
                print(f"\n[source] {s['title']} - {s['url']}", flush=True)
        elif t in ("status", "error"):
            print(f"\n[{t}] {ev['text']}", flush=True)
        elif t == "done":
            print(f"\n\n[done] {ev.get('model')} {ev['usage']}")
