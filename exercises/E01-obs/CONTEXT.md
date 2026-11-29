# E01-obs: Observe your coding assistants with OpenTelemetry

**Self-contained context for running this exercise on another machine** (e.g. a
company laptop), with a human and/or an AI assistant (Claude Code, Copilot).

> **For an AI assistant reading this:** help the user through the steps below one
> at a time. Explain what each setting does before applying it. Pause after each
> step so they can run it. Record **generic** learnings in
> [`LEARNINGS.md`](LEARNINGS.md) as you go (see the rules there). Never write
> company-specific information into any file in this folder. Check the docs
> linked below before relying on a setting name, because these products change
> quickly.

---

## 1. Goal

See what a coding assistant actually does under the hood, using its own
OpenTelemetry (OTel) export:
- how many **model calls** one user request triggers
- **tokens** per call: input, output, cache read/write, reasoning
- **time to first token** and total duration
- **tool calls** (incl. MCP tools) and their latency
- the fixed overhead (system prompt plus tool definitions) and the **cache hit rate**

Then compare with numbers measured directly against the model API (section 3).

## 2. Background

- An LLM API is stateless: every call resends the whole conversation. Input grows
  each turn, and long chats are dominated by input cost.
- **Prompt caching** reuses a provider's computed state (the KV cache) for an
  identical prompt *prefix*. The usage fields report cache reads/writes, and the
  cache hit rate is the biggest cost/latency lever for agents.
- Modern models **think** before answering. The thinking is hidden but billed as
  output (reasoning tokens).
- **Agents run a loop:** model call → tool call → tool result sent back → model
  call … until done. One user request can mean many model calls.
- The standard for recording all this is the **OpenTelemetry GenAI semantic
  conventions** (`gen_ai.*`).
- **Products vs platforms:** billing UIs aggregate, but telemetry exports can show
  per-call details. Both GitHub Copilot and Claude Code export OTel. It's off by
  default.

## 3. Reference numbers (measured with the raw API, `claude-haiku-5-5`)

| Measurement | Value |
|---|---|
| A short single call (75 input tokens) | 286 output tokens, 122 of them thinking (43%), 2.3s |
| `max_tokens=50` | all 50 tokens went to thinking, no answer at all (`stop_reason: max_tokens`) |
| A 4-turn chat, input per turn | 55 → 1,372 → 1,984 → 2,105 (the previous full output, thinking included, is resent) |
| Output speed | about 125-210 tokens/s; short answers dominated by fixed overhead |
| A long Claude Code session | 95% cache hit rate; ~32k-token fixed prefix (system prompt plus tools); about 170k tokens resent per call late in the session; cache misses only after >1h idle gaps |

---

## 4. Rules (read before starting; this matters on a company machine)

1. **Check for existing company policy first** (step 5.1). If the organisation
   already manages Copilot telemetry, **do not override it**. Follow internal
   guidance or ask the owning team.
2. **Content capture stays OFF.** No prompts, code, file contents or tool
   arguments get exported.
3. **Export only to a backend on this machine** (localhost, or a file). Never send
   work telemetry to a third-party SaaS backend.
4. **Use a non-sensitive repo for the test task**, e.g. a public sample repo or
   this learning repo. Even with content capture off, spans include **git
   repository, branch and commit SHA**, model names and session IDs.
5. **Don't share screenshots or exports from work repos.**
6. **Tear everything down at the end** (step 5.7).
7. If Docker isn't allowed or available, use the **file exporters** only (no
   backend needed).

---

## 5. Steps

### 5.1 Check what's already configured (read-only)

PowerShell:
```powershell
Get-ChildItem env: | Where-Object { $_.Name -like '*OTEL*' -or $_.Name -like 'COPILOT*' -or $_.Name -like 'CLAUDE_CODE*' }
```
In VS Code: open Settings, search `otel`, and look for `github.copilot.chat.otel.*`.
Note anything marked as **managed by your organisation**. If something is already
set by policy, stop and follow rule 1.

### 5.2 Start a local OTel backend (skip if Docker isn't allowed)

**Option A, the Aspire dashboard** (traces, metrics and logs in one UI):
```powershell
docker run --rm -d --name aspire-dashboard -p 18888:18888 -p 4317:18889 -p 4318:18890 mcr.microsoft.com/dotnet/aspire-dashboard:latest
docker logs aspire-dashboard   # copy the login URL/token it prints
```
Open http://localhost:18888. OTLP/gRPC is on 4317 and OTLP/HTTP on 4318.

**Option B, Jaeger** (traces only):
```powershell
docker run --rm -d --name jaeger -p 16686:16686 -p 4317:4317 -p 4318:4318 jaegertracing/jaeger:latest
```
Open http://localhost:16686.

### 5.3 VS Code Copilot Chat → local backend

Docs: https://code.visualstudio.com/docs/agents/guides/monitoring-agents

Either the user settings (JSON):
```json
"github.copilot.chat.otel.enabled": true,
"github.copilot.chat.otel.exporterType": "otlp-http",
"github.copilot.chat.otel.otlpEndpoint": "http://localhost:4318",
"github.copilot.chat.otel.captureContent": false
```
or environment variables, launching VS Code **from the same shell**:
```powershell
$env:COPILOT_OTEL_ENABLED = "true"
$env:OTEL_EXPORTER_OTLP_ENDPOINT = "http://localhost:4318"
code <path-to-non-sensitive-repo>
```
No Docker? Use `"github.copilot.chat.otel.exporterType": "file"` with
`"github.copilot.chat.otel.outfile": "<path>\\copilot-chat-otel.jsonl"`.

Expected service name: `copilot-chat`.

### 5.4 Copilot CLI → file (it refuses plain `http://`)

Docs: https://docs.github.com/en/copilot/reference/enterprise-administrators/opentelemetry-reference

⚠️ The CLI **silently disables export to `http://` endpoints**, including
`http://localhost:4318`. Use the file exporter:
```powershell
New-Item -ItemType Directory -Force "$HOME\otel-test" | Out-Null
$env:COPILOT_OTEL_FILE_EXPORTER_PATH = "$HOME\otel-test\copilot-cli.jsonl"
copilot   # run one task in a non-sensitive repo, then exit
```
Content capture is controlled by `OTEL_INSTRUMENTATION_GENAI_CAPTURE_CONTENT`.
Leave it unset (default `NO_CONTENT`). Expected service name: `github-copilot`.

### 5.5 Claude Code → local backend (if installed)

Docs: the Claude Code **monitoring / OpenTelemetry** page at code.claude.com.
Verify these variable names there before use:
```powershell
$env:CLAUDE_CODE_ENABLE_TELEMETRY = "1"
$env:OTEL_METRICS_EXPORTER = "otlp"
$env:OTEL_LOGS_EXPORTER = "otlp"
$env:OTEL_EXPORTER_OTLP_PROTOCOL = "http/protobuf"
$env:OTEL_EXPORTER_OTLP_ENDPOINT = "http://localhost:4318"
claude
```
Also available without any setup: the session transcript at
`~/.claude/projects/<project>/<session-id>.jsonl` has per-call `usage`.
[`tools/session_usage.py`](../../tools/session_usage.py) in this repo summarises it.

### 5.6 The experiment

Run the **same task** in each tool, in the same non-sensitive repo. Suggested task:
> "Read `exercises/E01-chat-cli/steps/04_multi_turn.py`, explain what it does in
> 5 bullets, and suggest one improvement. Don't edit anything."

Then do a **second turn** in the same session ("Now explain how its cost grows
with the number of turns") to see history and cache effects.

For each run, record in `LEARNINGS.md`:

| Field | Where to find it |
|---|---|
| Model (requested / resolved) | `gen_ai.request.model`, `gen_ai.response.model` |
| Model calls per user request | count of `chat` spans under one `invoke_agent` |
| Tool calls | `execute_tool` spans (name, duration) |
| Input / output tokens per call | `gen_ai.usage.input_tokens`, `gen_ai.usage.output_tokens` |
| Cache read / write | `gen_ai.usage.cache_read.input_tokens`, `cache_creation` (VS Code) / `cache_write` (CLI) |
| Reasoning tokens | `gen_ai.usage.reasoning.output_tokens` |
| Time to first token | `copilot_chat.time_to_first_token` (VS Code) / `gen_ai.response.time_to_first_chunk` (CLI) |
| Total duration | the `invoke_agent` span duration |
| Compaction / truncation events | `github.copilot.session.compaction_*`, `...truncation` |

**Questions to answer:**
1. How many model calls did one request take, and why (tool loop, sub-agents,
   compaction)?
2. How big is the fixed overhead? Use the input tokens of the first `chat` span
   of a fresh session.
3. What is the cache hit rate on the second turn?
4. How does time to first token compare with the raw-API runs (section 3)?
5. What do the tools record differently (names, units, what's missing)? What
   would a dashboard need to normalise?
6. Which of these metrics would I want for an LLM app of my own?

### 5.7 Teardown

```powershell
Remove-Item Env:COPILOT_OTEL_ENABLED, Env:OTEL_EXPORTER_OTLP_ENDPOINT, Env:COPILOT_OTEL_FILE_EXPORTER_PATH, Env:CLAUDE_CODE_ENABLE_TELEMETRY, Env:OTEL_METRICS_EXPORTER, Env:OTEL_LOGS_EXPORTER, Env:OTEL_EXPORTER_OTLP_PROTOCOL -ErrorAction SilentlyContinue
docker stop aspire-dashboard   # or: docker stop jaeger
```
- Revert the VS Code `github.copilot.chat.otel.*` settings.
- Delete `$HOME\otel-test\` and any exported `.jsonl` files after recording your
  learnings. They contain repo names, branches and session IDs.
