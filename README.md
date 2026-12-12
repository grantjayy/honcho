# Honcho Oren

Honcho Oren is a fork of [Honcho](https://github.com/plastic-labs/honcho), the memory server for AI agents from Plastic Labs. It ships the models and limits that we run as Hermes Agent memory, with better search on top. It keeps the upstream API, so any Honcho client works with it.

## Why

- Focused searches return the most relevant conclusions. Honcho Oren reranks the vector candidates with Voyage AI before it picks the top results.
- Filtered vector searches recover more matches. Upstream stops after 40 index candidates, so a 75-row search for one peer returned 17 to 38 rows.
- The deriver does not lose a batch when a reasoning model spends its whole output budget on thinking. The empty answer now triggers a retry and then the fallback model.
- Every LLM call attempt writes one log line with the model, effort, attempt and token counts. You can price your usage from the logs.
- `config.toml.example` holds the settings that we run, on public API endpoints.

## Requirements

- Docker with Docker Compose v2.
- An [OpenRouter](https://openrouter.ai) key (`OPENROUTER_API_KEY`) for the deriver, dialectic, summary and dream models.
- A [Voyage AI](https://www.voyageai.com) key (`VOYAGE_API_KEY`) for embeddings and reranking. Every embedding call fails without it.

Honcho Oren does not need Hermes Agent. To use it as Hermes memory, see [Use it from Hermes Agent](#use-it-from-hermes-agent).

## Install with Docker Compose

1. Clone the repository.

   ```bash
   git clone https://github.com/grantjayy/honcho-oren.git
   cd honcho-oren
   ```

2. Copy the configuration. The Docker image includes `config.toml`, so rebuild the image after you change it.

   ```bash
   cp config.toml.example config.toml
   cp .env.template .env
   chmod 600 .env
   cp docker-compose.yml.example docker-compose.yml
   ```

3. Put your keys in `.env`: `OPENROUTER_API_KEY` and `VOYAGE_API_KEY`. Leave `LLM_OPENAI_API_KEY` unset. Honcho uses it for any model whose own key is empty, and every model in this example runs on OpenRouter.

4. Build the image.

   ```bash
   docker compose build
   ```

5. Create the log folder and keep it private. The logs hold peer IDs. The containers run as the image's `app` user, which has no root rights.

   On Linux, give the folder to the `app` user:

   ```bash
   mkdir -p logs
   chmod 700 logs
   APP_UID=$(docker compose run --rm --no-deps --entrypoint id api -u)
   sudo chown "$APP_UID" logs
   ```

   Read the logs with `sudo`. On Docker Desktop (macOS or Windows), run only `mkdir -m 700 logs`. Docker Desktop writes to the folder as your own user, and a folder that another user owns fails to mount.

6. Create the database schema.

   ```bash
   docker compose run --rm --entrypoint /app/.venv/bin/python api scripts/provision_db.py
   ```

7. Set the vector columns to 1024 dimensions. A new database starts at 1536, and the API refuses to start until the columns match `VECTOR_DIMENSIONS`.

   ```bash
   docker compose run --rm --entrypoint /app/.venv/bin/python api scripts/configure_embeddings.py --yes
   ```

8. Start the stack and check it.

   ```bash
   docker compose up -d
   curl http://127.0.0.1:8000/health
   ```

   The response is `{"status":"ok"}`. The API listens on `127.0.0.1:8000` only.

An existing Honcho database with 1536-dimension embeddings cannot switch in place. `configure_embeddings.py` refuses when the columns hold vectors. See [Changing Embeddings](docs/v3/contributing/changing-embeddings.mdx) for the rebuild path.

## Configuration

`config.toml.example` sets every model slot. Each slot names its key with `api_key_env`, and `.env.template` lists those keys. Environment variables override the file.

| Slot | Model (effort) | Fallback |
| --- | --- | --- |
| Deriver | `meta/muse-spark-1.2-contributor` (medium) | `x-ai/grok-4.3` |
| Dialectic, every level | `meta/muse-wonder` (high) | see below |
| Summary (off) | `x-ai/grok-4.3` (medium) | none |
| Dream deduction | `meta/muse-spark-1.3-contributor` (high) | none |
| Dream induction | `openai/gpt-6-luna` (high) | none |
| Embeddings | `voyage-4-large` | none |
| Rerank | `rerank-2.5` | vector order |

The dialectic fallbacks are `openai/gpt-oss-120b` for `minimal` and `low`, `x-ai/grok-4.3` for `medium`, and `openai/gpt-5.5` for `high` and `max`.

The two `-contributor` models are Meta's discounted mode. In this mode Meta may use your prompts and the replies to train its models. For the standard mode, use `meta/muse-spark-1.2` and `meta/muse-spark-1.3` instead, at a higher price.

Our own setup runs Muse Wonder in Meta's Contributor mode. That mode has no public pay-as-you-go API, so the example uses Standard mode. Standard mode costs about $4 input and $20 output per million tokens. Dialectic runs only on request.

Other settings that differ from upstream defaults:

- 32 deriver workers.
- Deriver batches of up to 8,192 input tokens. They run at once instead of waiting for 512 tokens (`FLUSH_ENABLED`).
- A dream at most every 4 hours.
- Summaries off and the Redis cache on.

## Use it from Hermes Agent

Hermes Agent talks to Honcho Oren through the [hermes-honcho-memory](https://github.com/grantjayy/hermes-honcho-memory) plugin. The plugin needs [Hermes Agent Oren](https://github.com/grantjayy/hermes-agent-oren) for its shared retrieval query. The server itself works with any Honcho client.

1. Install the plugin as its README describes.
2. Select it and point it at your server in the Hermes profile's `config.yaml`:

   ```yaml
   memory:
     provider: hermes-honcho-memory
   hermes-honcho-memory:
     base_url: http://127.0.0.1:8000
     workspace_id: hermes
   ```

3. Set `HONCHO_API_KEY` in the profile's secrets. The plugin does not start without a value. With auth off (the compose default), Honcho ignores the value.

Keep auth off only while the API listens on `127.0.0.1`. To turn auth on, follow these steps in order:

1. Generate a signing secret. Honcho signs and checks every token with it, so never reuse a value from an example.

   ```bash
   openssl rand -hex 32
   ```

2. Make sure only you can read `.env` (`chmod 600 .env`). In `.env`, set `AUTH_JWT_SECRET` to that secret and set `AUTH_USE_AUTH=true`. Then run `docker compose up -d` to restart the containers.
3. Create a token and put it in `HONCHO_API_KEY`:

   ```bash
   docker compose run --rm --entrypoint /app/.venv/bin/python api scripts/generate_jwt.py --workspace hermes --print-only
   ```

## How it works

### What this fork changes

A conclusion is a fact that Honcho derives about a peer (a user or an agent). These are the changes from upstream Honcho 3.7.0:

- **Voyage embeddings.** A new `voyage` embedding transport sends `input_type` (query or document) and `output_dtype`. The example uses `voyage-4-large` at 1024 dimensions.
- **Voyage reranking.** When a peer context request has a `search_query`, Honcho fetches 75 vector candidates, reranks them with `rerank-2.5`, and keeps the top 12. Without a Voyage key, or when the rerank call fails, it keeps the vector order.
- **Focused peer context.** With a `search_query`, peer context now returns at most 12 conclusions and leaves out the most frequent ones. A request can override this with `search_top_k`, `max_conclusions` or `include_most_frequent`.
- **Session context rerank.** Session context with a `search_query` uses the same 75-candidate rerank.
- **Iterative HNSW scan.** Every database connection sets `hnsw.iterative_scan = relaxed_order`. HNSW is the vector index. The scan keeps reading the index past its first candidates, so a filtered search recovers more matches. It still stops at pgvector's scan limits, so it can return fewer rows than requested. On a copy with 1.1 million rows, 75-row queries ran at 0.25 seconds (95th percentile). The strict order took 16 seconds.
- **Deriver retry on empty output.** A structured-output call that stops at `max_tokens` with no text raises an error. The retry and fallback chain then runs, instead of saving zero conclusions.
- **Model call log line.** Each provider attempt logs `LLM_CALL purpose=... model=... effort=... attempt=... fallback=... input_tokens=... output_tokens=...`.
- **Log files.** When `LOG_DIR` is set, the API and the deriver also write `api.log` and `deriver.log`. Each file rotates at 50 MB and keeps 10 old files. The compose example mounts `./logs` there.

### Which work calls a model

Use this list to estimate cost. The `LLM_CALL` lines in `logs/deriver.log` and `logs/api.log` give the real numbers.

- **Deriver:** one call for each batch of new messages from one speaker in one session. A call reads up to 8,192 tokens of messages and can write up to 16,000 tokens. It saves the conclusions for every peer that observes the speaker.
- **Embeddings:** one Voyage input for each stored message and each new conclusion, and one for each search query.
- **Rerank:** one Voyage call for each peer or session context request with a `search_query`.
- **Dream:** for each observer and observed pair, after 50 new conclusions and 60 minutes without new ones, at most every 4 hours. A dream runs two tool-using agents: deduction (up to 12 tool rounds) and induction (up to 10).
- **Dialectic:** only when a client calls peer or workspace chat (`POST /v3/workspaces/{workspace_id}/peers/{peer_id}/chat` or `POST /v3/workspaces/{workspace_id}/chat`). It runs up to 3, 5, 2, 4 or 10 tool rounds for the `minimal` to `max` levels.
- **Summary:** off.

OpenRouter list prices on 2026-12-11, in US dollars per million input and output tokens:

- Muse Spark contributor: 0.10 and 0.20.
- Muse Wonder: 4.00 and 20.00.
- Grok 4.3: 1.25 and 2.50.
- GPT-6 Luna: 0.10 and 0.50.

## Tests

The tests need Postgres 15 with pgvector. CI uses the `pgvector/pgvector:pg15` image. The tests create and drop their own databases. Install every optional extra, because the vector store tests import LanceDB and Qdrant. This is the install that CI runs.

```bash
uv sync --all-extras --dev
DB_CONNECTION_URI=postgresql+psycopg://postgres:postgres@localhost:5432/postgres uv run pytest tests/
```

The fork's own tests are `tests/utils/test_rerank.py`, `tests/crud/test_document_rerank.py`, `tests/routes/test_session_context_rerank.py`, `tests/test_embedding_client_voyage.py`, `tests/test_hnsw_iterative_scan.py`, `tests/llm/test_structured_output_retry.py`, `tests/llm/test_llm_call_log_line.py` and `tests/telemetry/test_log_files.py`.

## License

AGPL-3.0, the same as upstream Honcho. See [LICENSE](LICENSE). To report a problem with this fork, see [CONTRIBUTING.md](CONTRIBUTING.md) and [SECURITY.md](SECURITY.md).

---

> **Upstream README.** Everything below this line is the upstream Honcho README. Its links to issues, Discord and the managed service refer to the Plastic Labs project, not to this fork.

<!-- markdownlint-disable MD033 -->
<div align="center">
  <a href="https://app.honcho.dev" target="_blank">
    <img src="assets/honcho.svg" alt="Honcho" width="400">
  </a>
</div>
<!-- markdownlint-enable MD033 -->

---

![Static Badge](https://img.shields.io/badge/Server-3.8.0-blue)
[![PyPI version](https://img.shields.io/pypi/v/honcho-ai.svg)](https://pypi.org/project/honcho-ai/)
[![NPM version](https://img.shields.io/npm/v/@honcho-ai/sdk.svg)](https://npmjs.org/package/@honcho-ai/sdk)
[![CLI](https://img.shields.io/pypi/v/honcho-cli.svg?label=honcho-cli)](https://pypi.org/project/honcho-cli/)
[![Discord](https://img.shields.io/discord/1016845111637839922?style=flat&logo=discord&logoColor=23ffffff&label=Plastic%20Labs&labelColor=235865F2)](https://discord.gg/honcho)

**Honcho is memory infrastructure for building stateful agents that understand changing people, agents, groups, projects, and ideas over time.**

Store messages and events, let Honcho reason in the background, then query peer representations, session context, search results, or natural-language insights from any model or framework. Use it managed at [api.honcho.dev](https://api.honcho.dev), run a local stack with [`honcho start`](#cli), or self-host the FastAPI server yourself.

Using Honcho as your memory system will earn your agents higher retention, more trust, and help you build data moats to out-compete incumbents.

> Honcho has defined the Pareto Frontier of Agent Memory. Watch the [video](https://x.com/honchodotdev/status/2002090546521911703?s=20), check out our [evals page](https://honcho.dev/evals/), and read the [blog post](https://blog.plasticlabs.ai/research/Benchmarking-Honcho) for more detail.

## Contents

- [Start Here](#start-here)
- [Why Honcho](#why-honcho)
- [The Honcho Loop](#the-honcho-loop)
- [Quickstart](#quickstart)
- [What Honcho Gives You](#what-honcho-gives-you)
- [Integrations](#integrations)
- [CLI](#cli)
- [Core Concepts](#core-concepts)
- [Benchmarks & Evals](#benchmarks--evals)
- [Self-hosting](#self-hosting)
- [Configuration](#configuration)
- [Architecture](#architecture)
- [SDKs](#sdks)
- [Learn More](#learn-more)
- [Contributing](#contributing)
- [License](#license)

The Honcho project is split between several repositories, with this one hosting the core service logic — implemented as a FastAPI server. Client SDKs for Python and TypeScript live in the [`sdks/`](./sdks) directory. The [`honcho-cli`](./honcho-cli) package lives here too.

## Start Here

| I want to...                           | Path                                                       | Get started                   |
| -------------------------------------- | ---------------------------------------------------------- | ----------------------------- |
| Give my coding agent persistent memory | Claude Code, Cursor, Grok Bot, OpenCode, Kilo Code, OpenClaw, Hermes, or any MCP client | [Integrations](#integrations) |
| Add memory to my product               | Python or TypeScript SDK                                   | [Quickstart](#quickstart)     |
| Run Honcho locally                     | Install CLI, then `honcho start --setup`                   | [CLI](#cli)                   |
| Inspect a deployment                   | `honcho workspace inspect`, `honcho doctor`                | [CLI](#cli)                   |
| Self-host from source                  | Docker Compose or local development                        | [Self-hosting](#self-hosting) |

## Why Honcho

| Capability              | What it means                                                                        |
| ----------------------- | ------------------------------------------------------------------------------------ |
| Reasoning-first memory  | Extracts conclusions from conversations and events, not just matching chunks.        |
| Peer-centric model      | Tracks users, agents, groups, projects, and ideas as entities that change over time. |
| Multi-peer perspective  | Models what one peer knows about another when configured.                            |
| Managed or self-hosted  | Use `api.honcho.dev`, `honcho start` locally, or run the FastAPI server yourself.    |
| Agent-tool integrations | MCP, Claude Code, Cursor, Grok Bot, OpenCode, Kilo Code, OpenClaw, Hermes.  |

## The Honcho Loop

1. **Store** conversations, events, documents, or tool traces as messages on a session.
2. **Reason** — Honcho processes the queue in the background and updates peer representations.
3. **Query** — ask Honcho for context, search results, peer representations, or a natural-language answer.
4. **Inject** — drop the result into any LLM call or agent framework.

Concretely: workspaces hold peers, peers participate in sessions, messages live on sessions, and Honcho builds a per-peer representation that you query through the [Chat Endpoint](https://honcho.dev/docs/v3/documentation/features/chat) or directly.

## Quickstart

Get an API key at [app.honcho.dev](https://app.honcho.dev) — when you sign up you'll be prompted to join an organization, which gets its own dedicated Honcho instance. Or install the CLI and run [`honcho start --setup`](#cli), then point the SDK at `http://localhost:8000`.

### Python

```bash
pip install honcho-ai
# or: uv add honcho-ai
# or: poetry add honcho-ai
```

```python
import os
from honcho import Honcho

# Managed service uses api.honcho.dev by default. For self-hosted, pass
# base_url="http://localhost:8000" or set HONCHO_URL.
honcho = Honcho(
    workspace_id="my-app-testing",
    api_key=os.environ["HONCHO_API_KEY"],
)

# 1. Store: peers and messages on a session
alice = honcho.peer("alice")
tutor = honcho.peer("tutor")
session = honcho.session("session-1")
session.add_messages([
    alice.message("Hey there — can you help me with my math homework?"),
    tutor.message("Absolutely. Send me your first problem!"),
])

# 2. Reason: happens asynchronously in the background.

# 3. Query: ask Honcho what it knows, or pull prompt-ready context.
answer = alice.chat("What learning styles does the user respond to best?")
context = session.context(summary=True, tokens=10_000)

# 4. Inject: hand the context to your model of choice.
from openai import OpenAI
client = OpenAI()
completion = client.chat.completions.create(
    model=os.environ.get("OPENAI_MODEL", "gpt-4o-mini"),
    messages=context.to_openai(assistant=tutor),
)
```

### TypeScript

```bash
npm install @honcho-ai/sdk
# or: bun add @honcho-ai/sdk
```

```typescript
import { Honcho } from "@honcho-ai/sdk";
import OpenAI from "openai";

const honcho = new Honcho({
  workspaceId: "my-app-testing",
  apiKey: process.env.HONCHO_API_KEY,
});

const alice = await honcho.peer("alice");
const tutor = await honcho.peer("tutor");
const session = await honcho.session("session-1");
await session.addMessages([
  alice.message("Hey there — can you help me with my math homework?"),
  tutor.message("Absolutely. Send me your first problem!"),
]);

const answer = await alice.chat(
  "What learning styles does the user respond to best?",
);
const context = await session.context({ summary: true, tokens: 10_000 });

const openai = new OpenAI();
const completion = await openai.chat.completions.create({
  model: process.env.OPENAI_MODEL ?? "gpt-4o-mini",
  messages: context.toOpenAI({ assistant: tutor }),
});
```

> **Note:** background reasoning is asynchronous. Newly-added messages may take a moment to be reflected in chat/representation responses; for low-latency reads, use the [`representation`](https://honcho.dev/docs/v3/documentation/features/representation) endpoint.

## What Honcho Gives You

| Need                               | API                                                             |
| ---------------------------------- | --------------------------------------------------------------- |
| Save interaction history           | `session.add_messages(...)`                                     |
| Ask what Honcho knows about a peer | `peer.chat(...)`                                                |
| Ask across the whole workspace     | `honcho.chat(...)` / `honcho.chat_stream(...)`                  |
| Get prompt-ready context           | `session.context(...).to_openai(...)` / `.to_anthropic(...)`    |
| Hybrid search (BM25 + vector)      | `peer.search(...)`, `session.search(...)`, `honcho.search(...)` |
| Low-latency static representations | `peer.representation(...)`, `session.representation(...)`       |
| Import documents                   | `session.upload_file(...)`                                      |
| Inspect background processing      | `honcho.queue_status(...)`                                      |

See the full [SDK Reference](https://honcho.dev/docs/v3/documentation/reference/sdk) and [API Reference](https://honcho.dev/docs/v3/api-reference/introduction).

## Integrations

Honcho ships a first-party memory plugin for every major coding agent. They all read the same
`~/.honcho/config.json`, so one key configures all of them — and pointing two at the same `workspace`
gives them one shared memory.

One command finds the agents on your machine and adds Honcho to the ones you pick:

```bash
uvx honcho-cli install
```

It installs the plugin for Claude Code, Hermes, OpenClaw and Pi, and the MCP server and skill for Codex, using each agent's own CLI. It asks for your API key if `~/.honcho/config.json` doesn't have one yet. For any other agent it finds, it links to that agent's setup guide. To install one agent by hand, use the table below.

| Agent            | Install                                                 | Source                                                             |
| ---------------- | ------------------------------------------------------- | ------------------------------------------------------------------ |
| Claude Code      | `/plugin marketplace add plastic-labs/claude-honcho`    | [claude-honcho](https://github.com/plastic-labs/claude-honcho)     |
| Codex            | `npm install -g @honcho-ai/codex-honcho`                | [codex-honcho](https://github.com/plastic-labs/codex-honcho)       |
| Cursor           | Install **Honcho** from the Cursor Marketplace          | [integrations/cursor](integrations/cursor/)                        |
| Grok Bot         | **Add to Grok Bot** from the Honcho plugin page         | [integrations/cursor](integrations/cursor/)                        |
| DeepSeek Harness | `dsh plugin --profile <name> add @honcho-ai/dsh-honcho` | [dsh-honcho](https://github.com/plastic-labs/dsh-honcho)           |
| OpenCode         | `opencode plugin "@honcho-ai/opencode-honcho" --global` | [opencode-honcho](https://github.com/plastic-labs/opencode-honcho) |
| Kilo Code        | `kilo plugin @honcho-ai/kilo-honcho --global`           | [kilo-honcho](kilo-honcho/)                                        |
| OpenClaw         | `openclaw plugins install @honcho-ai/openclaw-honcho`   | [openclaw-honcho](https://github.com/plastic-labs/openclaw-honcho) |
| Pi               | `pi install npm:@honcho-ai/pi-honcho`                   | [pi-honcho](https://github.com/plastic-labs/pi-honcho)             |
| Hermes           | `hermes memory setup`                                   | built in upstream                                                  |
| Any MCP client   | `claude mcp add honcho --transport http ...`            | [MCP guide](https://honcho.dev/docs/v3/guides/integrations/mcp)    |

Get a key at [app.honcho.dev](https://app.honcho.dev), then `honcho init` (or `uv tool install honcho-cli && honcho init`) writes it to `~/.honcho/config.json` once for every integration. Cursor and Grok Bot are the exception: the marketplace plugin signs in with OAuth, and `honcho init` is optional there (in Cursor it turns on automatic capture).

### Claude Code

Two ways, depending on how deep you want to go:

**Plugin (richer integration — recommended for Claude Code users):**

```text
/plugin marketplace add plastic-labs/claude-honcho
/plugin install honcho@honcho
```

**Raw MCP (works in any MCP client — Cursor, Cline, Windsurf, etc.):**

```bash
claude mcp add honcho \
  --transport http \
  --url "https://mcp.honcho.dev" \
  --header "Authorization: Bearer hch-your-key-here" \
  --header "X-Honcho-User-Name: YourName"
```

Details: [Claude Code guide](https://honcho.dev/docs/v3/guides/integrations/claude-code) · [MCP guide](https://honcho.dev/docs/v3/guides/integrations/mcp) · [repo](https://github.com/plastic-labs/claude-honcho).

### Codex

```bash
npm install -g @honcho-ai/codex-honcho
codex-honcho install      # registers hooks + MCP + skill in ~/.codex
```

Restart Codex to load the hooks. Details: [Codex guide](https://honcho.dev/docs/v3/guides/integrations/codex) · [repo](https://github.com/plastic-labs/codex-honcho).

### Cursor and Grok Bot

One Cursor Marketplace listing serves both. In Cursor, open **Customize**, install **Honcho**, authenticate the `honcho` MCP server, then run `/honcho-setup` once. In Grok Bot, add **Honcho** under **Connect apps** (or **Add to Grok Bot** from the plugin page) and ask a Bot to set up Honcho. The plugin connects to the hosted MCP server over OAuth and ships the skills that drive the memory loop, so nothing runs locally.
Details: [Cursor guide](https://honcho.dev/docs/v3/guides/integrations/cursor) · [Grok Bot guide](https://honcho.dev/docs/v3/guides/integrations/grok-bot) · [source](integrations/cursor/).

### DeepSeek Harness

```bash
dsh plugin --profile <name> add @honcho-ai/dsh-honcho
```

A native Cordis plugin. It injects memory into the system prompt and captures new information from the session event feed. The model gets three tools — honcho_search, honcho_chat, and honcho_remember — and you can run /honcho to check status.
Details: [DeepSeek Harness guide](https://honcho.dev/docs/v3/guides/integrations/deepseek-harness) · [repo](https://github.com/plastic-labs/dsh-honcho).

### OpenCode

```bash
opencode plugin "@honcho-ai/opencode-honcho" --global
```

Details: [OpenCode guide](https://honcho.dev/docs/v3/guides/integrations/opencode) · [repo](https://github.com/plastic-labs/opencode-honcho).

### Kilo Code

```bash
kilo plugin @honcho-ai/kilo-honcho --global
```

One install covers the Kilo CLI, the VS Code extension, and the JetBrains plugin, since all three run the same Kilo server.
Details: [Kilo Code guide](https://honcho.dev/docs/v3/guides/integrations/kilo) · [source](kilo-honcho/).

### OpenClaw

```bash
openclaw plugins install @honcho-ai/openclaw-honcho
openclaw honcho setup
openclaw gateway --force
```

`openclaw honcho setup` prompts for your API key, writes the config, and optionally migrates legacy `MEMORY.md` / `USER.md` / `IDENTITY.md` files into Honcho (non-destructive — originals are never deleted). Details: [OpenClaw guide](https://honcho.dev/docs/v3/guides/integrations/openclaw) · [repo](https://github.com/plastic-labs/openclaw-honcho).

### Hermes

```bash
hermes memory setup   # select "honcho", point at api.honcho.dev or your local server
```

Details: [Hermes guide](https://honcho.dev/docs/v3/guides/integrations/hermes).

### Add Honcho to your own codebase (agent skill)

For wiring the Honcho SDK into an existing application, install the integration skill — it explores your codebase, asks about integration preferences, generates the SDK setup, and verifies it works:

```bash
npx skills add plastic-labs/honcho
```

Then invoke `/honcho-integration` in Claude Code (or `/honcho-dev:integrate` via the plugin marketplace). The same command also installs the memory skills — `honcho-memory` (concepts: the recall/record loop, session and peer strategy, plus how to connect and drive an MCP-connected Honcho) and `honcho-cli` (inspecting a deployment, or running a local stack with `honcho start`). Details: [agentic development guide](https://honcho.dev/docs/v3/documentation/introduction/vibecoding).

### Other MCP clients

The same `claude mcp add` form (or its client-specific equivalent) works in any MCP-compatible client. See [MCP guide](https://honcho.dev/docs/v3/guides/integrations/mcp).

## CLI

[`honcho-cli`](https://pypi.org/project/honcho-cli/) inspects a Honcho deployment from the terminal, or runs a personal local stack with Docker.

```bash
uv tool install honcho-cli
honcho init                 # Honcho API key or browser login + server URL
honcho install              # add Honcho to the AI agents on this machine
honcho start --setup basic  # local stack: LLM provider key + Docker
honcho doctor
```

`honcho init` authenticates the CLI against a Honcho server. `honcho start --setup` is a separate step: it writes the LLM provider key the local deriver needs and starts API + deriver + Postgres + Redis.

Full commands and local-stack details: [CLI reference](https://honcho.dev/docs/v3/documentation/reference/cli) · [`honcho-cli/README.md`](./honcho-cli/README.md). To develop the server from source, see [Self-hosting](#self-hosting).

## Core Concepts

Honcho organises everything around **peers** — humans and AI agents alike are first-class entities. The peer model enables:

- Multi-participant sessions with mixed human and AI agents
- Configurable observation settings (which peers observe which others)
- Flexible identity management for all participants
- Support for complex multi-agent interactions

Peers exchange messages within sessions; Honcho reasons over those messages to build a representation of each peer that you can query.

- **Workspace** (formerly App): top-level container; isolates data between use cases.
- **Peer** (formerly User): any participant — human user or AI agent.
- **Session**: a conversation context; many-to-many with peers.
- **Scope**: a named grouping of sessions that bounds recall (chat, representation, search) to those members.
- **Message**: an atomic data unit (peer-to-peer communication or ingested document chunk).

What you query out of Honcho:

- **Conclusions** — what Honcho has extracted about a peer (deductive and inductive). Exposed via the [conclusions API](https://honcho.dev/docs/v3/api-reference/introduction).
- **Representations** — static, low-latency snapshots of what Honcho knows about a peer (optionally session-scoped).
- **Peer Cards** — compact identity summaries.
- **Session context / summaries** — prompt-ready bundles for long-running conversations.

<!-- markdownlint-disable MD033 -->
<details>
<summary>Internal storage (Collections &amp; Documents)</summary>

Internally, Honcho stores peer-related observations in **collections** of vector-embedded **documents**. Collections are keyed by `(observer, observed)` peer pairs — the same mechanism powers self-representation (`observer == observed`) and cross-peer modelling (peer X's understanding of peer Y). These primitives are not exposed directly; the Conclusions API is the public surface.

</details>
<!-- markdownlint-enable MD033 -->

<!-- TODO(vineeth/marketing): write the "Honcho vs RAG / vector DB / memory-only" comparison.
     Audit recommendation referenced; copy intentionally deferred to avoid inventing
     positioning claims unsupported by primary sources. -->

## Benchmarks &amp; Evals

Honcho's evals span LongMemEval, LoCoMo, and other long-conversation benchmarks. See the [evals page](https://honcho.dev/evals/), the [research blog post](https://blog.plasticlabs.ai/research/Benchmarking-Honcho), and the [Pareto-frontier announcement video](https://x.com/honchodotdev/status/2002090546521911703?s=20) for methodology and reproducible results.

## Self-hosting

Honcho is open source under AGPL-3.0. To **run** a personal instance, install the CLI (`uv tool install honcho-cli`) and then [`honcho start --setup`](#cli). The paths below are for building from source, contributing, or deploying without the CLI.

### Quick start (from source, Docker)

```bash
git clone https://github.com/plastic-labs/honcho.git
cd honcho
cp docker-compose.yml.example docker-compose.yml
cp .env.template .env       # set LLM_OPENAI_API_KEY (see "LLM provider" below for OpenRouter etc.)
docker compose up
```

Then point the SDKs at it:

```python
honcho = Honcho(workspace_id="my-app-testing", base_url="http://localhost:8000")
# or: export HONCHO_URL=http://localhost:8000
```

<!-- markdownlint-disable MD033 -->
<details>
<summary>Without Docker (manual setup)</summary>

Everything below runs directly on the host — no Docker required. You need:

- [uv](https://docs.astral.sh/uv/) (it installs the required Python, 3.13+, for you)
- PostgreSQL with the [pgvector](https://github.com/pgvector/pgvector) extension, local or managed
- An API key for one LLM provider

Redis is optional; caching is off by default (`CACHE_ENABLED=false`).

1. **Clone and install**

```bash
git clone https://github.com/plastic-labs/honcho.git
cd honcho
uv sync
```

2. **Set up PostgreSQL with pgvector**

Install Postgres and pgvector natively, then create a `honcho` role and database and enable the extensions in it as a superuser.

On Ubuntu/Debian:

```bash
# Postgres and pgvector majors must match the distro's packaged version.
# Ubuntu 24.04:
sudo apt install postgresql-16 postgresql-16-pgvector
# Debian 12:
sudo apt install postgresql-15 postgresql-15-pgvector
# Other versions: add the PostgreSQL APT repo (apt.postgresql.org) first.

sudo -u postgres psql -c "CREATE ROLE honcho LOGIN PASSWORD 'honcho';"
sudo -u postgres createdb -O honcho honcho
sudo -u postgres psql -d honcho -c "CREATE EXTENSION IF NOT EXISTS vector;"
sudo -u postgres psql -d honcho -c "CREATE EXTENSION IF NOT EXISTS pg_trgm;"  # optional, speeds up message search
```

On macOS, Homebrew makes your login user the superuser, so drop the `sudo -u postgres`:

```bash
brew install postgresql@17 pgvector
brew services start postgresql@17

psql -d postgres -c "CREATE ROLE honcho LOGIN PASSWORD 'honcho';"
createdb -O honcho honcho
psql -d honcho -c "CREATE EXTENSION IF NOT EXISTS vector;"
psql -d honcho -c "CREATE EXTENSION IF NOT EXISTS pg_trgm;"
```

A managed Postgres that offers pgvector (Supabase, Neon, RDS, and so on) works too. Enable the same extensions in its database.

3. **Configure `.env`**

```bash
cp .env.template .env
```

Only two settings are required:

```env
DB_CONNECTION_URI=postgresql+psycopg://honcho:honcho@localhost:5432/honcho
LLM_OPENAI_API_KEY=sk-...
```

`DB_CONNECTION_URI` must use the `postgresql+psycopg` prefix (a SQLAlchemy requirement).

**LLM provider.** You need one key, not one per vendor. Every feature defaults to `openai / gpt-5.4-mini`, and embeddings default to `openai / text-embedding-3-small`. To use OpenRouter or another OpenAI-compatible endpoint (Together, Fireworks, vLLM, Ollama, LiteLLM), put that provider's key in `LLM_OPENAI_API_KEY` and set the model and base URL on each feature in `.env`:

```env
LLM_OPENAI_API_KEY=sk-or-v1-...
DERIVER_MODEL_CONFIG__MODEL=google/gemini-2.5-flash
DERIVER_MODEL_CONFIG__OVERRIDES__BASE_URL=https://openrouter.ai/api/v1
# ...repeat for DIALECTIC_LEVELS__*, SUMMARY_*, DREAM_*
```

Models must support tool calling. If your provider doesn't serve embeddings, point `EMBEDDING_MODEL_CONFIG__*` at one that does. See [`.env.template`](./.env.template) for every per-feature line, and the [configuration guide](https://honcho.dev/docs/v3/contributing/configuration#llm-configuration) for direct Anthropic/Gemini keys and mixing providers.

**Auth.** Auth is off by default (`AUTH_USE_AUTH=false`). Turn it on before exposing the server to a network. Enabling it requires a JWT secret, which you can generate with:

```bash
python scripts/generate_jwt_secret.py
```

This will generate a JWT secret and print it to the console. You can then set
the `AUTH_JWT_SECRET` environment variable. This is required for `AUTH_USE_AUTH`:

```env
AUTH_JWT_SECRET=<generated_secret>
```

Once auth is enabled, use `scripts/generate_jwt.py` to mint tokens for local
development and scripting:

```bash
# Admin token (full access, no expiry)
uv run python scripts/generate_jwt.py --admin

# Admin token expiring in 24 hours
uv run python scripts/generate_jwt.py --admin --expires 24h

# Admin token for a tenant -- required when MULTI_TENANT is enabled, since a
# token with no tenant claim is rejected for every caller, admin included
uv run python scripts/generate_jwt.py --admin --tenant acme

# Workspace-scoped token
uv run python scripts/generate_jwt.py --workspace my-workspace --expires 30d

# Capture a token for use in curl/scripts
TOKEN=$(uv run python scripts/generate_jwt.py --admin --print-only)
curl -H "Authorization: Bearer $TOKEN" http://localhost:8000/v3/workspaces
```

Duration units: `s` (seconds), `m` (minutes), `h` (hours), `d` (days), `w` (weeks), `y` (years).

4. **Run database migrations**

```bash
uv run alembic upgrade head
```

Migrations hold a session-level advisory lock, so they need a session-mode connection (direct Postgres or a session pooler), not a transaction-mode pooler. A Supabase-style `:6543` port is rewritten to `:5432` automatically.

5. **Launch Honcho**

Two processes need to run alongside the database.

**Start the API server:**

```bash
uv run fastapi dev src/main.py                  # local development, reloads on code changes
uv run fastapi run --host 0.0.0.0 src/main.py   # on a server
```

**Start a background worker (deriver):**

In a separate terminal, run:

```bash
uv run python -m src.deriver
```

The deriver generates representations, summaries, peer cards, and manages dreaming tasks. You can increase the number of derivers to improve runtime efficiency.

For verification steps and production notes, see [Self-hosting docs → Manual Setup](https://honcho.dev/docs/v3/contributing/self-hosting#manual-setup).

</details>
<!-- markdownlint-enable MD033 -->

Contributors: install the git hooks with `uv run pre-commit install --hook-type pre-commit --hook-type commit-msg --hook-type pre-push`. Tests only run at push time, so a clean commit is not a clean push. Deploying to Fly.io: see [Self-hosting docs → Deploying on Fly.io](https://honcho.dev/docs/v3/contributing/self-hosting#deploying-on-fly-io).

### Multi-tenant mode

`MULTI_TENANT=true` makes one Honcho serve many tenants on one database, with
row-level security scoping every query to the tenant bound on the connection.
Honcho does not create the roles itself; the startup validator checks them and
refuses to boot otherwise. The database needs these roles (the first and the
last may be one role):

- the migration role (`DB_OWNER_CONNECTION_URI`, falling back to
  `DB_CONNECTION_URI` when unset), which owns the schema and runs
  `alembic upgrade head`, created `WITH LOGIN BYPASSRLS`. Message search runs
  through a `SECURITY DEFINER` function owned by this role: the full-text and
  `ILIKE` operators are not leakproof, so under RLS the content indexes cannot
  serve them, and the function reads as its owner, pinned to the bound tenant. If the function was
  created by a role without `BYPASSRLS`, boot fails with the repair:
  `ALTER FUNCTION message_text_matches_page(...) OWNER TO <the BYPASSRLS role>`
  (the full signature is in the error);
- the app role (`DB_CONNECTION_URI`), an ordinary role with no `BYPASSRLS`, which
  every tenant-scoped query runs as. It needs `GRANT EXECUTE ON FUNCTION
  message_text_matches_page(...) TO <app role>`, which `alembic upgrade head`
  grants with the flag on: EXECUTE is revoked from PUBLIC so no other role can
  reach the function's RLS bypass, and boot fails with the exact statement when
  the grant is missing;
- the service role (`DB_SERVICE_CONNECTION_URI`), `WITH LOGIN BYPASSRLS`, for the
  cross-tenant background work (the deriver claim, the reconciler).

Every tenant table needs `ENABLE` and `FORCE ROW LEVEL SECURITY`, a policy
`USING (tenant_id = current_setting('app.tenant', true)) WITH CHECK (...)`, and
`SELECT, INSERT, UPDATE, DELETE` granted to the app and service roles. With the
flag on, `alembic upgrade head` applies all of that itself after the revisions
run, so a release that adds a tenant table needs nothing by hand; the roles come
from `DB_CONNECTION_URI` and `DB_SERVICE_CONNECTION_URI`. The connection must
not go through a transaction-mode pooler. Self-hosted single-tenant installs
leave the flag off; none of this applies then.

A single-tenant instance can still name the tenant that owns its data with
`TENANT_ID`, with the flag off.

## Configuration

Honcho uses a flexible configuration system that supports both TOML files and environment variables. Configuration values are loaded in priority order: **environment variables > `.env` file > `config.toml` > defaults**.

Copy the example file to get started:

```bash
cp config.toml.example config.toml
```

The file is organized by subsystem — `[app]`, `[db]`, `[auth]`, `[cache]`, `[llm]`, `[deriver]`, `[dialectic]`, `[summary]`, `[dream]`, `[peer_card]`, `[webhook]`, `[metrics]`, `[telemetry]`, `[vector_store]`, and `[sentry]`. Any value can be overridden by an environment variable named `{SECTION}_{KEY}`, using `__` for nesting (`DIALECTIC_LEVELS__low__MODEL_CONFIG__MODEL`), or just `{KEY}` for app-level settings.

See the [configuration reference](https://honcho.dev/docs/v3/contributing/configuration) for every available option, and [`.env.template`](./.env.template) for an annotated list of environment variables.

## Architecture

Honcho splits into two services: **Storage** (workspaces, peers, sessions, scopes, messages, internal collections) and **Insights** (reasoning, conclusions, representations, summaries, the chat endpoint). Storage is synchronous via the API; Insights is asynchronous via a background queue consumed by the deriver worker process.

**Key features:**

- **Rich Reasoning System** — multiple implementation methods that extract conclusions from interactions and build comprehensive representations of peers
- **Chat Endpoint** — reasoning-informed responses that integrate conclusions with current context
- **Background Processing** — asynchronous processing pipeline for expensive operations like representation updates and session summarization
- **Multi-Provider Support** — configurable LLM providers for different use cases

<!-- markdownlint-disable MD033 MD001 -->
<details>
<summary>Storage primitives in detail</summary>

Honcho contains several different primitives used for storing application and
peer data. This data is used for managing conversations, modeling peer
identity, building RAG applications, and more.

The philosophy behind Honcho is to provide a platform that is peer-centric and
easily scalable from a single user to a million.

Below is a mapping of the different primitives and their relationships.

```
Workspaces
├── Peers ←──────────────────┐
│   ├── Sessions             │
│   └── (internal collections, keyed by observer/observed peer pair)
│                            │
├── Scopes ←─────────────────┤ (many-to-many with sessions)
│                            │
└── Sessions ←───────────────┤ (many-to-many with peers)
    ├── Peers ───────────────┘
    └── Messages (session-level)
```

**Relationship Details:**

- A **Workspace** contains multiple **Peers** and **Scopes**.
- **Peers** and **Sessions** have a many-to-many relationship (peers can participate in multiple sessions, sessions can have multiple peers).
- **Scopes** and **Sessions** have a many-to-many relationship (a session can belong to several scopes; a scope groups many sessions).
- **Messages** belong to a session and are labelled by their source peer.
- **Internal collections** of vector-embedded **documents** are keyed by `(observer, observed)` peer pairs. They are not directly exposed via the API; the observations stored in them are exposed as **Conclusions**.

Users familiar with APIs such as the OpenAI Assistants API will be familiar with
much of the mapping here.

#### Workspaces

This is the top level construct of Honcho. Developers can register different
`Workspaces` for different assistants, agents, AI enabled features, etc. It is a way to
isolate data between use cases and provide multi-tenant capabilities.

#### Peers

Within a `Workspace` everything revolves around a `Peer`. The `Peer` object
represents any participant in the system — whether human users or AI agents.
This unified model enables complex multi-participant interactions.

#### Sessions

The `Session` object represents a set of interactions between `Peers` within a
`Workspace`. Other applications may refer to this as a thread or conversation.
Sessions can involve multiple peers with configurable observation settings.
A session can optionally join one or more **Scopes** at creation, or later via
the scopes API.

#### Scopes

A `Scope` is a named grouping of sessions inside a `Workspace`. It is a
visibility boundary on recall: chat, representation, session context, and
workspace search answered through a scope see only what happened in that
scope's member sessions. The underlying peers keep their unified
representations across everything they have participated in.

Developers manage scopes through the scopes API (`honcho.scope(...)` /
`honcho.scopes()`) and an optional `scopes` field on session create — not
through observer/observed configuration. Adding a session that already has
messages copies its existing explicit conclusions into the scope (no
re-derivation); removing one reconciles those copies back out. Query
backfill progress with the scope `status` endpoint.

A single scope name answers from that scope's collection and card. A list of
scopes restricts recall to the union of their member sessions. Empty scopes
fail closed. `scope` is mutually exclusive with `session` / `filters` on the
same read.

#### Messages

The `Message` represents an atomic data unit that exists at the session level:
communication between peers within a session context. All messages are labelled
by their source peer and can be processed asynchronously to update their
representations. This flexible design allows for both conversational interactions
and broader data ingestion for personality modelling.

</details>
<!-- markdownlint-enable MD033 MD001 -->

<!-- markdownlint-disable MD033 -->
<details>
<summary>Reasoning pipeline</summary>

The reasoning functionality of Honcho is built on top of the Storage service. As
`Messages` and `Sessions` are created for `Peers`, Honcho will asynchronously
reason about peer psychology to derive facts about them and store them
in reserved internal collections.

A high level summary of the pipeline is as follows:

1. Messages are created via the API.
2. Derivation tasks are enqueued for background processing, including:
   - `representation`: update representations of `Peers`.
   - `summary`: create summaries of `Sessions`.
3. Session-based queue processing ensures proper ordering.
4. Results are stored internally and surfaced via the Conclusions API, Representations, Peer Cards, and the Chat Endpoint.

</details>
<!-- markdownlint-enable MD033 -->

<!-- markdownlint-disable MD033 MD001 -->
<details>
<summary>Retrieving data and insights</summary>

Honcho exposes several different ways to retrieve data from the system to best
serve the needs of any given application.

#### Get Context

In long-running conversations with an LLM, the context window can fill up
quickly. To address this, Honcho provides a `context`
endpoint that returns a combination of messages, conclusions, summaries from a
session up to a provided token limit.

Use this to keep sessions going indefinitely. If you'd like to see this in action, try out [Honcho Chat](https://honcho.chat).

#### Search

There are several search endpoints that let developers query messages at the
`Workspace`, `Session`, or `Peer` level using a hybrid search strategy.

Requests can include advanced filters to further refine
the results.

#### Chat API

The flagship interface for using these insights is the [Chat Endpoint](https://honcho.dev/docs/v3/documentation/features/chat) (`POST /peers/{peer_id}/chat`). It takes natural-language requests to get data about a peer and returns reasoning-grounded responses. Examples:

- Asking Honcho for a generic or specific insight about the peer.
- Asking Honcho to hydrate a prompt with data about the peer's behaviour.
- Asking Honcho for a second opinion on how to respond.
- Getting personalised responses that incorporate long-term facts and context.

#### Representations

For low-latency use cases, Honcho provides access to a `representation` endpoint that returns a static document with insights about a peer in the context of a particular session. Use this to quickly add context to a prompt without having to wait for an LLM response.

</details>
<!-- markdownlint-enable MD033 MD001 -->

## SDKs

- **Python** — [`honcho-ai`](https://pypi.org/project/honcho-ai/) on PyPI · source in [`sdks/python/`](./sdks/python)
- **TypeScript** — [`@honcho-ai/sdk`](https://www.npmjs.com/package/@honcho-ai/sdk) on npm · source in [`sdks/typescript/`](./sdks/typescript)
- **CLI** — [`honcho-cli`](https://pypi.org/project/honcho-cli/) on PyPI · source in [`honcho-cli/`](./honcho-cli) · [CLI reference](https://honcho.dev/docs/v3/documentation/reference/cli)

SDKs are versioned independently of the server. Current SDK versions track each other; the server badge above reflects the deployed server version.

See the [SDK Reference](https://honcho.dev/docs/v3/documentation/reference/sdk) for full API surface, the [API Reference](https://honcho.dev/docs/v3/api-reference/introduction) for the raw HTTP API, and per-SDK example folders for runnable demos.

## Learn More

- [Developer documentation](https://honcho.dev/docs/) — full API surface, guides, integrations.
- [CLI reference](https://honcho.dev/docs/v3/documentation/reference/cli) — local stack, inspect/debug commands, scripting.
- [Plastic Labs blog](https://blog.plasticlabs.ai/) — design philosophy and history of the project.

## Contributing

**Pull requests are limited to maintainers.** If you find a bug or want a change, please [open an issue](https://github.com/plastic-labs/honcho/issues/new/choose) instead. If you think your work is an exception, make the case in [Discord](http://discord.gg/honcho), where maintainers are most active.

See [CONTRIBUTING.md](./CONTRIBUTING.md) for the full process, an architecture walkthrough, and a map of where to change what. For vulnerabilities, see [SECURITY.md](./SECURITY.md) — note that Honcho does not operate a bug bounty.

## License

Honcho is licensed under the AGPL-3.0 License. Learn more at the [License file](./LICENSE).
