# Research Agent

Ask a question. The AI searches the web, reads the best sources, cross-checks them, and streams back a cited report.

Works with your own key from any of:

| Provider | Key starts with | Web search used | Get a key |
|---|---|---|---|
| Claude (Anthropic) | `sk-ant-` | Claude web search + web fetch | console.anthropic.com |
| OpenAI | `sk-` | Responses API `web_search` tool | platform.openai.com/api-keys |
| Google Gemini | `AIza` | Grounding with Google Search | aistudio.google.com/apikey |

The app detects the provider from the key, asks that provider which models the key can use, and shows them in a dropdown with a sensible default (Claude: `claude-opus-5-5`; OpenAI and Gemini: their newest full-size model).

## Setup

```powershell
py -3.11 -m venv .venv
.venv\Scripts\pip install -r requirements.txt
```

## Run

```powershell
.venv\Scripts\python app.py
```

Then open http://localhost:8000 (not the `static/index.html` file directly), paste a key, and ask away.

Terminal version: set `RESEARCH_API_KEY` to any supported key, then:

```powershell
.venv\Scripts\python research_agent.py "your question here"
```

## Deploy

[![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy?repo=https://github.com/m4nn2609-dot/research-agent)

`render.yaml` sets up a free Render web service: it installs `requirements.txt`, runs uvicorn on Render's `$PORT`, and health-checks `/healthz`. No secrets are needed, because users bring their own keys. Free services sleep after about 15 minutes idle, so the first visit after that takes about a minute to wake up.

## Keys and privacy

The key travels to this app's server in the `X-Api-Key` header with each request. The server uses it for that request only and never stores or logs it. It's kept in the browser only if you tick "Remember on this device". If you put this online for other people, serve it over HTTPS.

## Files

- `research_agent.py`: detects the provider and sends the run to the right backend; also the CLI
- `claude_research.py`, `openai_research.py`, `gemini_research.py`: one backend per provider, all producing the same stream of events
- `prompt.py`: shared research instructions, so reports look the same whichever key is used
- `app.py`: FastAPI server (`/api/models`, `/api/research`)
- `static/index.html`: the page

## Notes

- The depth setting (Quick / Thorough / Deep dive) sets thinking effort for Claude and OpenAI. Gemini uses its own default.
- Each provider bills tokens plus web searches. Pages it reads count as input tokens, so a run is usually a few cents to under a dollar on full-size models.
- Gemini source links are Google redirect URLs that open the original page.
