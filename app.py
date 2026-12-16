"""Web server for the research agent. Run: python app.py, then open http://localhost:8000

Bring-your-own-key: each user enters their own Claude, OpenAI or Gemini API key in the
page. It is sent with each request in the X-Api-Key header, used for that request only,
and never stored or logged by the server.
"""

import json
import queue
import threading
from pathlib import Path

from fastapi import FastAPI, Header
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel

from research_agent import KEY_HELP, list_models, run_research

STATIC = Path(__file__).parent / "static"

app = FastAPI(title="Research Agent")


class ResearchRequest(BaseModel):
    question: str
    depth: str = "high"
    model: str | None = None


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/healthz")
def healthz():
    return {"ok": True}


@app.post("/api/models")
def models(x_api_key: str | None = Header(default=None)):
    key = (x_api_key or "").strip()
    if not key:
        return JSONResponse({"error": "Enter an API key first. " + KEY_HELP})
    return JSONResponse(list_models(key))


HEARTBEAT_SECONDS = 15
_END = object()


def _sse(events):
    """Turn events into Server-Sent Events, with a comment line every few seconds while
    the model is quietly thinking, so hosting proxies don't close an idle connection."""
    q: queue.Queue = queue.Queue()

    def pump():
        try:
            for event in events:
                q.put(event)
        except Exception as e:  # never leave the client hanging
            q.put({"type": "error", "text": f"{type(e).__name__}: {e}"})
        finally:
            q.put(_END)

    threading.Thread(target=pump, daemon=True).start()
    while True:
        try:
            event = q.get(timeout=HEARTBEAT_SECONDS)
        except queue.Empty:
            yield ": keep-alive\n\n"
            continue
        if event is _END:
            return
        yield f"data: {json.dumps(event)}\n\n"


@app.post("/api/research")
def research(req: ResearchRequest, x_api_key: str | None = Header(default=None)):
    key = (x_api_key or "").strip()
    if not key:
        events = iter([{"type": "error", "text": "Enter an API key first. " + KEY_HELP}])
    else:
        events = run_research(req.question, req.depth, api_key=key, model=req.model)

    return StreamingResponse(
        _sse(events),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


if __name__ == "__main__":
    # Local run. Hosts like Render start uvicorn themselves (see render.yaml).
    import os

    import uvicorn

    uvicorn.run(app, host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", "8000")))
