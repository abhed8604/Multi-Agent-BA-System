# Multi-Agent BA System

A multi-agent AI business analyst assistant that answers plain-English questions by picking the right tool for the job — SQL for database numbers, RAG for internal company PDFs, web search for current info, or a straight LLM call for everything else.

Instead of cramming a database schema, company policies, and search tools into one messy prompt, a small supervisor routes each question to a focused specialist built with **LangGraph**.

## What it handles

| Question type | Agent | Example you can ask |
|---|---|---|
| Sales, customers, artists, tracks | **SQL Agent** | "Which genre brought in the most revenue?" |
| Internal company docs & policies | **RAG Agent** | "What is our customer return policy?" |
| Current events / outside research | **Web Agent** | "What are the latest trends in music streaming?" |
| General questions, explanations, math | **LLM Agent** | "What's the difference between a primary key and a foreign key?" |

## How it's wired together

```
                    ┌─────────────┐
                    │  Supervisor │  (Groq LLM + structured Route output)
                    └──────┬──────┘
                           │
       ┌───────────┬───────┴───────┬────────────┐
       ▼           ▼               ▼            ▼
  ┌─────────┐ ┌─────────┐    ┌───────────┐ ┌──────────┐
  │   SQL   │ │   RAG   │    │    Web    │ │   LLM    │
  │  Agent  │ │  Agent  │    │   Agent   │ │  Agent   │
  └─────────┘ └─────────┘    └───────────┘ └──────────┘
```

The whole flow is a LangGraph `StateGraph` with `MemorySaver` checkpointing keyed by a per-chat `thread_id`.

- **Supervisor** (`graph/supervisior.py`): Uses a Pydantic structured-output schema (`sql | rag | web | llm`) instead of fragile text parsing to decide where a question goes.
- **SQL Agent** (`agents/cust_sql_agent.py`): Generates SQLite queries against the Chinook schema (11 tables), checks them with `sqlparse` (must be a single `SELECT`, blocks DDL), runs `EXPLAIN QUERY PLAN` first, and retries up to 3 times by feeding the SQLite error back to the model.
- **RAG Agent** (`agents/rag_agent.py`): Searches a prebuilt FAISS index over 9 internal PDFs in `data/docs/` (return policy, employee handbook, loyalty program, marketing strategy, privacy policy, product catalog, store operations manual, subscription FAQ, vendor agreement) using `sentence-transformers/all-MiniLM-L6-v2` embeddings. If the answer isn't in the retrieved chunks, it says so instead of making one up.
- **Web Agent** (`agents/web_agent.py`): Queries Tavily (`max_results=3`) and summarizes the results.
- **LLM Agent** (`graph/nodes.py`): Handles general questions directly with `llama-3.3-70b-versatile` on Groq (`temperature=0.0`).

## Tech stack

- **LLM**: Groq API (`llama-3.3-70b-versatile`)
- **Orchestration**: LangGraph & LangChain
- **RAG**: FAISS + `sentence-transformers/all-MiniLM-L6-v2`
- **Database**: SQLite (Chinook sample DB)
- **SQL check**: `sqlparse`
- **Web search**: Tavily API
- **UI**: Streamlit (plus a simple CLI)
- **Tracing**: LangSmith

## Project layout

```text
.
├── agents/
│   ├── model.py              # Shared Groq LLM client
│   ├── cust_sql_agent.py     # SQL generation, validation, retry loop
│   ├── rag_agent.py          # Runtime FAISS retrieval + answer prompt
│   ├── rag_agent_setup.py    # One-time script to rebuild the FAISS index
│   └── web_agent.py          # Tavily-backed web search agent
├── graph/
│   ├── state.py              # LangGraph state definition
│   ├── supervisior.py        # Structured-output routing logic
│   ├── nodes.py              # Graph nodes wrapping each agent
│   └── graph_builder.py      # Graph wiring, conditional edges, memory
├── data/
│   ├── Chinook.sqlite        # Sample business database (11 tables)
│   ├── docs/                 # 9 source PDFs for RAG
│   └── faiss_index/          # Prebuilt vector store (committed for quick start)
├── app.py                    # Streamlit chat UI
├── main.py                   # CLI entry point
├── config.py                 # .env loading & tracing setup
├── test.ipynb                # Scratch notebook used during development
└── requirements.txt
```

## Getting started

### 1. Create a virtual environment and install dependencies

Using [`uv`](https://docs.astral.sh/uv/) (faster):

```powershell
uv venv .venv
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
```

Or with standard Python `venv`:

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Add your `.env` file

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_key
TAVILY_API_KEY=your_tavily_key
LANGSMITH_API_KEY=your_langsmith_key   # optional
```

> `GROQ_API_KEY` and `TAVILY_API_KEY` are both checked at startup (`TavilySearch` initializes when the graph is imported). If you don't have a Tavily key yet and just want to try SQL, RAG, and general chat, set `$env:TAVILY_API_KEY="disabled"` in your shell before running.

### 3. Run the app

Streamlit UI:

```powershell
.venv\Scripts\streamlit.exe run app.py
```

CLI:

```powershell
.venv\Scripts\python.exe main.py
```

> On the very first run, `sentence-transformers/all-MiniLM-L6-v2` will download from Hugging Face and cache locally, so startup takes a little longer the first time.

### 4. Rebuilding the RAG index (optional)

A prebuilt FAISS index is already included in `data/faiss_index/`. If you swap or add PDFs in `data/docs/`, run it as a module from the repo root:

```powershell
.venv\Scripts\python.exe -m agents.rag_agent_setup
```

## Design notes & current limitations

A few deliberate trade-offs and known rough edges as the project stands right now:

- **Why Chinook?** A clean, familiar 11-table schema keeps the focus on routing and SQL generation instead of data cleaning. The flip side is it has no cost or margin columns, so profit-margin questions can't be answered from it.
- **Custom SQL loop over `create_sql_agent`**: Building it by hand keeps the generate → validate → `EXPLAIN` → execute → retry flow easy to read and debug.
- **SQL safety isn't production-grade**: `validate_sql` blocks non-`SELECT` statements and DDL tokens, not full access control, DML/SQLite pragmas, or query cost limits. Also, the first `generate_sql()` call runs outside the `try/except` retry loop.
- **Memory scope**: `MemorySaver` stores full history per session thread, but currently only the general `llm_node` receives the full message list — `supervisor`, `sql`, `rag`, and `web` only read the latest message. There's also no persistence across app restarts.
- **Local FAISS pickle**: `rag_agent.py` loads `data/faiss_index/` with `allow_dangerous_deserialization=True`, which is fine for your own local index but not for untrusted files.
- **LangSmith tracing**: `config.py` turns on `LANGCHAIN_TRACING_V2=true` unconditionally, even when `LANGSMITH_API_KEY` isn't set.
- **Small leftovers**: `graph/supervisior.py` has a typo in its filename, and `requirements.txt` still includes a few unused packages (`fastapi`, `uvicorn`, `pandas`, `plotly`).
