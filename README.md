# Text to SQL Query AI Assistant Converter

This repository consists of a simple application powered by Streamlit that
utilises an open source Large Language Model that generates SQL querys from
natural laugange input. It allows you to efficiently create SQl queries to
provide downstream data analysis for business users and stakeholders, through a read-only agent that answers plain-English questions about any SQLite `.db` file by writing, validating and running SQL for you.

## Overview

Upload a SQLite database, ask a question, and get the generated SQL, a results table (with CSV download) and a short written answer. The agent is a [LangGraph](https://langchain-ai.github.io/langgraph/) state machine served by FastAPI, with a Streamlit client. The LLM is Groq-hosted `qwen/qwen3.8-27b`, configurable in `utils/config.yaml`. The agent never modifies your database.

## Architecture

System overview:

```mermaid
flowchart LR
    UI["Streamlit UI<br/>app.py"] -->|HTTP| API["FastAPI<br/>api.py"]
    API --> AG["LangGraph agent<br/>src/sql_agent/"]
    AG <-->|prompts| LLM["Groq LLM"]
    AG -->|"schema context"| SP["SchemaProvider<br/>retriever.py"]
    AG -->|"validated SELECT"| DB[("SQLite file<br/>read-only")]
    API -->|"uploads"| REG["DatabaseRegistry<br/>db_registry.py"]
    AG -.->|"history per thread_id"| CK[("Checkpoint DB")]
```

Agent graph:

```mermaid
flowchart TD
    START([START]) --> GEN["Generate SQL Query"]
    GEN -->|"CANNOT_ANSWER"| DEC["decline"]
    GEN -->|"SQL"| EXE["Execute SQL query"]
    EXE --> RT{"Result ok?"}
    RT -->|"error: retry"| GEN
    RT -->|"ok"| PP["postprocess<br/>optional converters"]
    PP --> SUM["summarize"]
    SUM --> END1([END])
    DEC --> END2([END])
```

- `generate_sql` builds a prompt from the question and the schema of the
  request's database, then asks the LLM for one query. If the request cannot be
  answered read-only (a write, or off-topic) process from the database tables, the model answers `CANNOT_ANSWER`
  and the graph ends at `decline` without running anything.
- `execute_sql` checks the query with the guardrail, runs it, and sets an error on a guardrail failure, a SQLite error or an empty result. The router then retries with that error text added to the prompt, up to `agent_loop.max_attempts` (default 3).
- `postprocess` applies the optional numeric converters before `summarize`, so the written answer and the table agree.
- `summarize` writes the answer from at most 20 result rows. Conversation history is kept per `thread_id` in a SQLite checkpoint file.

Safety and Security checks:

1. **Guardrails** (`guardrails.py`, sqlglot): Read-only access is allowed either
   via `SELECT` or `UNION`. No write or DDL statements is allowed.
2. **Read-only connection** (`executor.py`): Connection to SQlite database files
   are read-only, and long-running queries are stopped.
3. **Upload validation** (`db_registry.py`): DB file uploads must be of allowed
   format and within size limits

**Schema context**: the model needs to know which tables exist before it can write SQL. For small databases (8 tables or fewer), it gets every table. For bigger ones, sending everything would be too much, so the app looks for the tables most related to the question. It searches two ways: by meaning (FAISS) and by matching words (BM25). It also adds any tables linked to those matches, so joins still work. Each database keeps its own search index, so results from one database never mix with another's.

Repository layout:

```
.
├── api.py                      # FastAPI app factory and endpoints
├── app.py                      # Streamlit client
├── src/sql_agent/
│   ├── graph.py                # LangGraph wiring and routing
│   ├── nodes.py                # generate / execute / postprocess / summarize / decline / give_up
│   ├── prompts/                # LLM prompt templates as .md files (generate_sql, retry_feedback, summarize, conversion_note)
│   ├── state.py                # AgentState shared by all nodes
│   ├── guardrails.py           # sqlglot SELECT-only validation, LIMIT cap
│   ├── executor.py             # read-only SQLite connection, query timeout
│   ├── retriever.py            # per-database schema context (full or hybrid retrieval)
│   └── postprocess/            # optional converters: currency, units (pint), durations, numbers, datetime; per-database detection
├── utils/
│   ├── config.yaml             # all settings
│   ├── llm.py                  # builds the chat model (Groq by default)
│   ├── schema.py               # introspects tables, foreign keys, sample rows
│   ├── db_registry.py          # upload validation, db_id to path, TTL cleanup
│   └── helpers.py              # SQL output cleaning, currency parsing helpers
├── db/                         # sample databases
└── tests/                      # pytest suite (fake LLM, fixture databases)
```

## Installation & Setup

Requires Python 3.10 or newer and [uv](https://docs.astral.sh/uv/).

```bash
git clone <repository_url>
cd text-to-sql
curl -LsSf https://astral.sh/uv/install.sh | sh   # skip if uv is installed
uv sync
```

Check that `llm.model_name` in `utils/config.yaml` is a model currently
available on your Groq account. Ensure GROQ API key is configured.

| Variable | Required (Yes/No) | Description |
|---|---|---|
| `GROQ_API_KEY` | Yes | Groq credential, read from the environment or `.env`. Never commit `.env`. |
| `API_BASE_URL` | No | Backend URL the Streamlit client calls. Default `http://127.0.0.1:8000`. |
| `CHAT_TIMEOUT_S` | No | Seconds the client waits for a `/chat` response. Default `90`. |

To change what the LLM is told, edit the Markdown templates in `src/sql_agent/prompts/`. Placeholders use `{name}` syntax, and a literal brace must be written `{{` or `}}`.

| Template | Used by | Placeholders |
|---|---|---|
| `generate_sql.md` | `generate_sql`: writes the query, and holds the `CANNOT_ANSWER` rule | `question`, `db_schema`, `feedback` |
| `retry_feedback.md` | `generate_sql` on a retry: the failed SQL and its error | `sql`, `error` |
| `summarize.md` | `summarize`: writes the plain-English answer | `note`, `question`, `row_count`, `shown`, `sample` |
| `conversion_note.md` | `summarize`: names columns the converters changed | `parts` |

Keep `CANNOT_ANSWER` in `generate_sql.md`, because the decline path depends on that exact word. Run `uv run pytest` after editing a template, since the tests check the retry text.

Edit `utils/config.yaml` for everything else:

| Key | Description |
|---|---|
| `default_db` | Sample database served when a request has no `db_id` (`db/noshow.db`). |
| `llm` | `model_name`, `model_provider` (`groq`), `temperature`. |
| `retrieval` | `sample_limit` (sample rows per table sent to the LLM, `0` disables), `full_schema_max_tables`, `k`, hybrid weights, embedding model. The hybrid settings apply only to databases above the table cutoff and are experimental; see Known limitations. |
| `guardrails` | `max_rows`, `query_timeout_s`. |
| `agent_loop` | `max_attempts`: SQL generation attempts per question. `history_turns`: earlier turns shown to the model for follow-up questions (default 5, `0` turns it off). |
| `uploads` | `dir`, `max_mb`, `ttl_hours` (uploads unused for this long are deleted), `cleanup_interval_min` (how often the server checks for expired uploads). |
| `checkpoint_db` | SQLite file for conversation history. |
| `logging` | `enabled` (master switch, default `true`; env `LOGGING_ENABLED` overrides), `level` (default `INFO`) and `log_questions` (default `false`). See Logging below. |
| `postprocess` | `default_enabled` converters and per-converter settings: currency rates, unit targets, duration target, date order. |

Uploaded databases aren't lost when the server restarts. On startup, the server reloads them from `uploads.dir`, so existing `db_id` values still work.

An upload is deleted once it hasn't been used for `ttl_hours`. Any schema or chat request counts as use. The cleanup runs at startup, after each upload, and every `cleanup_interval_min minutes`. The server only remembers last use until it restarts, so after a restart each file's age is counted from when it was uploaded.

Embedding model is only needed for databases with more than `full_schema_max_tables` tables. It downloads the first time one of those is used (the Docker image includes it already).

## Usage

```bash
uv run uvicorn api:app --reload      # backend on :8000
uv run streamlit run app.py          # UI, in a second terminal
```

Run both commands from the repository root, because the paths in `utils/config.yaml` are relative to it.

### Docker

Needs a Docker engine (Docker Desktop, OrbStack or Colima) and `GROQ_API_KEY` in `.env`.

```bash
docker compose up --build            # UI on http://127.0.0.1:8501, API on :8000
docker compose down                  # stop; add -v to also delete uploads and history
```

- One image runs both services: `api` (uvicorn) and `ui` (Streamlit, which reaches the backend at `http://api:8000`). The UI waits for the API's health check before it starts.
- `GROQ_API_KEY` is read from `.env` when the container starts and is never copied into the image. `.dockerignore` also keeps out `temp_uploads/`, `data/` and every database except the sample `db/noshow.db`.
- Uploaded databases and conversation history are stored in the named volumes `uploads` and `checkpoints`, so they survive restarts and rebuilds.
- Both ports are bound to `127.0.0.1`. The API has no authentication, and anyone who can reach the UI can upload data that is sent to Groq. Put an authenticating proxy in front before exposing either service beyond your machine.
- The API runs a single worker, and you should run a single replica. Uploads and schema caches are held per process, so a `db_id` uploaded to one process doesn't exist in another.
- The embedding model is downloaded when the image is built. If you change `retrieval.embedding_model`, update `ARG EMBEDDING_MODEL` in the `Dockerfile` to match (`tests/test_docker_files.py` checks this).
- CI (`.github/workflows/ci.yml`) runs the tests, then builds the image and checks it with `docker compose`: health, permissions, volumes, UI-to-API. If the repository has a `GROQ_API_KEY` Actions secret, it also asks one real question about the sample database. That sends the sample's schema and a few sample rows to Groq and uses a little of your quota on every run. Without the secret (including PRs from forks) that step is skipped.
- On Linux, torch is installed from PyTorch's CPU-only index (`[tool.uv.sources]` in `pyproject.toml`), which keeps several GB of CUDA libraries out of the image.

1. Open the Streamlit page, upload a `.db`, `.sqlite` or `.sqlite3` file in the sidebar and click **Load database**. Skip this step to use the sample database.
2. Ask a question in the chat box. The page shows the answer, the results table, a CSV download, and an expander with the generated SQL and every attempt.
3. Click **New conversation** to clear the history for the current database.

Call the API directly with curl:

```bash
curl -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "How many rows are in each table?"}'
```

**Conversions.** Some databases store values as text: `USD$ 12.30`, `5 kg`, `2h 30m`, `1.2K`, `05/10/1973`. Converters turn them into plain numbers (or ISO 8601 dates) so sums, averages, sorting and comparisons are correct. Conversions are off by default. Choose them in the sidebar, or send `"conversions": ["auto"]` to `/chat`.

| Converter | Reads | Converts to |
|---|---|---|
| `currency` | `USD$ 12.30` | number in the base currency (static rates in `config.yaml`) |
| `units` | `5 kg`, `30 cm`, `98 °F` (length, mass, volume, temperature; uses [pint](https://pint.readthedocs.io/)) | one target unit per dimension |
| `durations` | `2h 30m`, `90 min`, `1:30:00` | one target unit (minutes by default) |
| `numbers` | `1,234.50`, `1.2K`, `3M`, `(123)` | plain numbers |
| `datetime` | `05/10/1973`, `01/01/2023 0:00`, `12 Mar 2024` | ISO 8601 text (`1973-10-05`) |

- **Auto-detect** `("auto")`: the first time a database is used, the app checks a sample of up to 200 values from each text column to find messy data, such as prices, measurements, durations, numbers or dates stored as text. It only turns on the converters that match something it found, and the sidebar shows which columns were detected. A database with no such columns works the same as before.
- **Works inside queries**: each converter is also a SQL function the model can call (`convert_currency`, `convert_units`, `convert_durations`, `convert_numbers`, `convert_datetime`), and the prompt tells it which columns need one. If the model sorts, compares or totals one of these columns without converting it first, the query is rejected and the model tries again. Text like `31/08/2023 9:58` sorts alphabetically rather than by date, so the results would be wrong without looking wrong.
- **Settings**: choose the units, currency, duration unit and date order (day first or month first) in the sidebar, or through the API, for example `"conversion_options"`: `{"units": {"length": "mi"}}`. `GET /conversions` lists the options.
- **Safe by default**: conversions only change the values in the results. Your database is never modified. Anything unclear is left as it is: a column that mixes day-first and month-first dates isn't converted, and a bare 5 m is read as 5 metres, not 5 minutes.

**Privacy.** Groq is a cloud API. The schema, sample rows (`retrieval.sample_limit`) and up to 20 result rows are sent to it. Do not upload data you cannot share with a third party.

### Test

```bash
uv run pytest                        # all tests
uv run pytest -m "not slow"          # skip tests that load the real embedding model
```

Tests use a fake LLM and fixture databases, so they need no API key. Tests marked `slow` load the real embedding model and need network access on the first run.

## API Reference

The backend also serves interactive OpenAPI docs at `http://127.0.0.1:8000/docs`.

### GET /health

Reports that the backend is running.

- **Request Body / Inputs**: none
- **Response / Expected Output**: `{"status": "ok"}`

### GET /conversions

Lists the configured converters and their settings, for the UI.

- **Request Body / Inputs**: none
- **Response / Expected Output**: `{"available": [{"name", "label", "options": [{"key", "label", "choices", "default"}]}], "default": [names]}`. The first entry, `auto`, has no options.

### POST /upload-db

Validates and stores an uploaded SQLite file, and returns its identifier. Invalid files return 400.

- **Request Body / Inputs**: multipart form with `file` (`.db`, `.sqlite` or `.sqlite3`, within `uploads.max_mb`)
- **Response / Expected Output**: `{"db_id": "<12-char id>"}`

### GET /schema

Lists the tables of a database. An unknown `db_id` returns 404.

- **Request Body / Inputs**: query parameter `db_id` (optional, defaults to the sample database)
- **Response / Expected Output**: `{"tables": [{"name", "columns": [..], "rows": int}], "convertible": [{"table", "column", "converter"}]}`

### POST /chat

Runs the agent for one question. An unknown `db_id` returns 404, an unknown conversion name returns 400, and a workflow error returns 500.

- **Request Body / Inputs**: `{"message": str, "thread_id": str?, "db_id": str?, "conversions": [str]?, "conversion_options": {name: {key: value}}?}`. Names are `auto` or converter names; omit `conversions` to use `postprocess.default_enabled`. An invalid name, option or value returns 400.
- **Response / Expected Output**: `{"thread_id", "answer", "sql", "columns", "rows", "truncated", "failed", "declined", "conversions_applied": [{"column", "converter", "detail"}], "attempts", "trace", "timings": [{"step", "ms"}]}`. `timings` lists each graph step run for this question in order, retries included.

## Logging

The API writes one JSON object per line to stdout, which `docker compose logs` and AWS CloudWatch collect as-is.

**Master switch.** `logging.enabled: false` in `utils/config.yaml` turns off every event below. The environment variable `LOGGING_ENABLED=true` or `false` overrides the config, so Docker (`.env`) or ECS can switch it without a new image; any other value stops the API at startup. Turning logging off leaves the API unchanged: responses still carry `X-Request-ID` and `/chat` still returns `timings`. Uvicorn's own access and error lines are separate and stay on.

Every event from one request carries that request's `request_id`, and `/chat` events also carry `thread_id`, so one filter on `request_id` shows a whole question from start to finish.

| Event | When | Main fields |
|---|---|---|
| `request` | every HTTP request | `method`, `path`, `status`, `duration_ms` |
| `step` | every time a graph step runs | `step`, `ms`, `outcome`, plus the step's details (below) |
| `route` | every routing decision | `from`, `decision` (`execute_sql`, `decline`, `retry`, `postprocess`, `give_up`), and for retries `attempt` and `max_attempts` |
| `chat` | every answered `/chat` | `db_id`, `attempts`, `failed`, `declined`, `rows` (the count only, never the values), `timings` |
| `error` | `/chat` fails with an exception | `error_type` |
| `startup` | API starts | model, provider, `max_attempts`, `history_turns`, `log_questions`, `uploads` restored |
| `upload` | every upload | `outcome` (`accepted`/`rejected`), `reason` (`suffix`, `size`, `header`, `unreadable`), `size_mb`, `db_id` |
| `cleanup` | expired uploads deleted | `removed` |
| `schema_cache` | a database's schema is read for the first time | `tables`, `mode` (`full` or `hybrid` retrieval), `build_ms` |
| `embedding_model_load` | the embedding model loads (first large database) | `model`, `ms` |

`outcome` values for `step` events:

| Step | Outcomes | Details |
|---|---|---|
| `generate_sql` | `sql_generated`, `declined`, `declined_after_full_schema` | `schema` (`full`/`partial`), `tables_shown`, `tables_total`, `history_turns`, `hint_columns`, `is_retry`, `full_schema_retry`, `llm_ms` |
| `execute_sql` | `ok`, `guardrail_rejected`, `raw_converted_column`, `sqlite_error`, `timeout`, `empty_result`, `conversion_error` | `attempt`, `rows`, `truncated`, `error_type` |
| `postprocess` | `converted`, `nothing_to_convert` | `converted` (column and converter names) |
| `summarize` | `ok` | `llm_ms`, `row_cap_note`, `history_saved`, `history_skipped_reason` |
| `decline` / `give_up` | `declined` / `gave_up` | `attempts` |

Any step that raises logs `outcome: "exception"` with its `error_type`.

Every response carries an `X-Request-ID` header holding the same ID as its log lines. If the caller sends its own `X-Request-ID` (for example a load balancer), it is reused when it is 1–64 letters, digits, `.`, `_` or `-`. Anything else is replaced with a new ID, so client-supplied text never reaches the logs unchecked.

Questions, SQL and error messages (SQLite errors quote the query) are **not** logged by default, because they describe the user's data. Result values are never logged. Set `logging.log_questions: true` to add the question and SQL to `chat` events and the SQL and error text to `step` events, for example while debugging locally.

In CI, the docker job prints the API's JSON lines on every run (step "API log lines"), and the Groq smoke test's summary includes the step timings.

The UI shows the same per-step timings under each answer's **Generated SQL and attempts** expander.

## Known limitations

- **Large schemas:** on databases with many tables, the retriever may pick extra tables or miss a needed one, which can lead to a declined question or a wrong query. Quality has only been tested on small synthetic databases.
- **Wide tables:** every column of a selected table is sent to the model, so very wide tables increase prompt size. Lower `retrieval.sample_limit` to reduce it.
- **Multi-table questions:** each question runs against a single database file, and joins on non-unique keys can inflate counts.
