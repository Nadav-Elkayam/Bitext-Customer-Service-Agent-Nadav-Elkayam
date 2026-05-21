# Bitext Customer Service Data Analyst Agent

LangGraph ReAct agent with query routing, typed dataset tools, Nebius LLM inference, FastMCP exposure, and an interactive CLI with full reasoning traces.

**Dataset:** [bitext/Bitext-customer-support-llm-chatbot-training-dataset](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset) on Hugging Face (~27k rows).

---

## Quick setup (< 5 minutes)

### 1. Clone and install dependencies

```bash
cd EX3
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS/Linux
pip install -r requirements.txt
```

Optional (LangGraph Studio):

```bash
pip install langgraph-cli==0.4.26
```

### 2. Configure environment

```bash
copy .env.example .env          # Windows
# cp .env.example .env          # macOS/Linux
```

Edit `.env` and set `NEBIUS_API_KEY` from the [Nebius Token Factory](https://tokenfactory.nebius.com/project/api-keys) dashboard.

### 3. Dataset (automatic on first run)

No manual download or CSV setup is required. On the first CLI, MCP, or Streamlit run, `main.py` loads the full Bitext train split via the Hugging Face `datasets` library (`load_dataset("bitext/Bitext-customer-support-llm-chatbot-training-dataset")`). The data is cached locally after the initial download (network required; may take about a minute).

### 4. Run the CLI

Use a **session ID** so episodic memory (`checkpoints.db`) and user profiles (`profile_<session>.json`) persist across restarts:

```bash
python main.py --session student_test_session
```

Example prompts:

- `What categories exist in the dataset?`
- `How many refund requests did we get?` (expects `filter_dataset` → `count_rows`)
- `Who won the 2024 Champions League?` (out-of-scope decline)

Type `quit` or `exit` to leave.

---

## CLI usage

Start the interactive loop with a named session (recommended for grading memory tasks):

```bash
python main.py --session student_test_session
```

The `--session` value maps to LangGraph’s `thread_id`. The same ID restores prior conversation turns from `checkpoints.db` and the distilled user profile from `profile_<session>.json` even after you exit and restart the app. Without a stable session name, each run uses `default_session` and may mix or lose the context you expect when testing follow-ups (“Show me 3 more”, “What about refunds?”).

Each turn prints:

1. **`--- Agent reasoning trace ---`** — router label, thoughts, tool calls, tool observations  
2. **`--- Final answer ---`** — assistant reply  

Set `VERBOSE_LOGGING=false` in `.env` to reduce extra `[graph]` / `[dataset]` messages.

---

## LangGraph Studio

```bash
langgraph dev
```

Open Studio with base URL `http://127.0.0.1:2024`. Graph entry point: `main.py:graph` (see `langgraph.json`).

---

## Task 3 - MCP Server

Core dataset tools and the full LangGraph agent are exposed via [FastMCP](https://gofastmcp.com/) over **stdio** (default transport).

### How to start the server

From the project root with your virtual environment active:

```bash
python main.py --server
```

The process downloads/loads the Bitext dataset once, then listens on stdin/stdout for MCP clients. Default `python main.py` (no flag) runs the interactive CLI.

Alternative (if `fastmcp` CLI is on your PATH):

```bash
fastmcp run main.py:mcp
```

### Exposed tools

| Tool | Purpose |
|------|---------|
| `filter_dataset` | Filter by `intent` and/or `category`; stores slice for `count_rows` |
| `count_rows` | Count rows from the last `filter_dataset` call (pass its `data_summary`) |
| `fetch_examples` | Return sample utterance/response rows (optional filters, `limit`) |
| `ask_analyst` | Run the full ReAct agent via LangGraph (`thread_id` for SqliteSaver + profile) |

**Multi-step counting:** call `filter_dataset` then `count_rows` in the **same server session** — they share the in-memory filter slice (`_filtered_df`).

### Connect a client — Claude Desktop

Edit Claude Desktop MCP config (e.g. `%APPDATA%\Claude\claude_desktop_config.json` on Windows). Use absolute paths to your venv Python and `main.py`:

```json
{
  "mcpServers": {
    "bitext-analyst": {
      "command": "C:/path/to/EX3/.venv/Scripts/python.exe",
      "args": [
        "C:/path/to/EX3/main.py",
        "--server"
      ],
      "cwd": "C:/path/to/EX3"
    }
  }
}
```

Restart Claude Desktop after saving. The three dataset tools appear alongside `ask_analyst`.

### Connect a client — Python (stdio)

`fastmcp` installs the MCP Python SDK. Example: chain `filter_dataset` → `count_rows`:

```python
import asyncio
import json
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

SERVER = StdioServerParameters(
    command="python",
    args=["main.py", "--server"],
    cwd=r"C:/path/to/EX3",
)


async def main() -> None:
    async with stdio_client(SERVER) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            filtered = await session.call_tool(
                "filter_dataset", {"intent": "get_refund"}
            )
            payload = json.loads(filtered.content[0].text)
            counted = await session.call_tool(
                "count_rows", {"data_summary": payload["data_summary"]}
            )
            print(counted.content[0].text)


if __name__ == "__main__":
    asyncio.run(main())
```

Run from the project directory (or set `cwd` as above). The first server start downloads the dataset from Hugging Face if not already cached.

---

## Architecture

```mermaid
flowchart TD
    START --> router
    router -->|out-of-scope| END
    router -->|structured or unstructured| agent
    agent -->|tool_calls| tools
    agent -->|final answer| profile_updater
    profile_updater --> END
    tools --> agent
```

| Component | Role |
|-----------|------|
| **Router** | Nebius LLM (+ heuristics) → `structured` / `unstructured` / `out-of-scope` |
| **Agent** | ReAct reasoning with tool schemas (max 12 iterations) |
| **Tools** | Pandas-backed Bitext analytics |
| **SqliteSaver** | Multi-turn checkpoints via `thread_id` (`checkpoints.db`) |
| **User profile** | Distilled facts in `profile_{session}.json` per `thread_id` (separate from message history) |

### LLM choice (Nebius Token Factory)

Default model: **`meta-llama/Llama-3.3-70B-Instruct`** on the [Nebius Token Factory](https://tokenfactory.nebius.com/) OpenAI-compatible API (set in `.env.example` as `NEBIUS_MODEL`).

We chose this model for strong reasoning on multi-step tool chains (e.g. `filter_dataset` → `count_rows`), reliable structured vs unstructured routing, and faithful summarization from tool output without inventing dataset statistics. The same endpoint is used for the router, ReAct agent, and profile updater.

Override via `NEBIUS_MODEL` in `.env` if needed.

### Routing logic

1. **Heuristic pass** — obvious off-topic queries (sports, poems, etc.) → immediate polite decline.  
2. **LLM router** — classifies dataset-related prompts as structured vs unstructured.  
3. **Agent** — structured queries use tools (often chained); unstructured queries use `get_agent_responses` / `fetch_examples` for summarization.

### Multi-step tool chaining (grading)

| Step | Tool | Example |
|------|------|---------|
| 1 | `filter_dataset(intent="get_refund")` | Narrow rows |
| 2 | `count_rows(data_summary=...)` | Count filtered slice |

Other tools: `list_all_categories`, `get_intent_distribution`, `fetch_examples`, `get_agent_responses`.

### Dataset loading and schema

Data is loaded once per process from Hugging Face (`datasets.load_dataset`, train split ~27k rows). Column `instruction` is renamed to `utterance` for tools and prompts.

| Internal column | Hugging Face column |
|-----------------|---------------------|
| `utterance` | `instruction` |
| `intent` | `intent` |
| `category` | `category` |
| `response` | `response` |

---

## Project layout

```
EX3/
├── main.py              # Agent, tools, CLI, MCP, graph export
├── app.py               # Streamlit web UI (Bonus A)
├── langgraph.json       # Studio / CLI discovery
├── requirements.txt
├── .env.example
└── README.md
```

Runtime artifacts (gitignored): `checkpoints.db`, `profile_<session>.json`, `.env`.

---

## Environment variables

| Variable | Description |
|----------|-------------|
| `NEBIUS_API_KEY` | Required. Nebius Token Factory API key |
| `NEBIUS_BASE_URL` | API base (default: `https://api.tokenfactory.nebius.com/v1/`) |
| `NEBIUS_MODEL` | Model id (default in `.env.example`: `meta-llama/Llama-3.3-70B-Instruct`) |
| `VERBOSE_LOGGING` | `true` / `false` |

---

## License note

The Bitext dataset is published under **CDLA-Sharing-1.0**. See the [dataset card](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset) for terms.

---

## Bonus A - Streamlit UI

Interactive web chat wrapping the same LangGraph agent (checkpoints + profiles per Session ID).

```bash
pip install -r requirements.txt   # includes streamlit
streamlit run app.py
```

- Use the sidebar **Session ID** to switch threads; the chat area clears, but `checkpoints.db` and `profile_<session>.json` restore context on the next message.
- Optional: `VERBOSE_LOGGING=false` in `.env` to reduce console logs while the UI is open.

---

## Bonus B - Interactive Query Recommender

The agent follows a **suggest → refine → confirm → execute** loop enforced in `SYSTEM_PROMPT` and `ROUTER_PROMPT` in `main.py`. The same behavior applies to the CLI, Streamlit (`app.py`), and MCP (`ask_analyst`).

| Step | User says | Expected |
|------|-----------|----------|
| 1 | Warm-up (e.g. "List categories") | Normal tool use; profile may update |
| 2 | "What should I query next?" | Specific Bitext suggestion + confirmation question; **no** tool calls in the trace |
| 3 | "I'd rather see examples instead" | Revised suggestion; still no tool calls |
| 4 | "Yes, go ahead" | Agreed tools run (`filter_dataset`, `fetch_examples`, etc.); answer from tool JSON |

**Regression:** Direct questions (e.g. "How many refund requests?") should still call tools immediately without asking for confirmation.

**MCP:** Use the same `thread_id` across turns so checkpoint history preserves the pending suggestion:

```python
ask_analyst("List categories", thread_id="bonus_b_test")
ask_analyst("What should I query next?", thread_id="bonus_b_test")
```
