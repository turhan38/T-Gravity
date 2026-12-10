# 🤖 T-Gravity — Comprehensive Technical Overview & Review Brief

> **Purpose of this document:** A code-accurate technical architecture overview of **T-Gravity** — covering every module, implemented feature, IPC protocol, and open roadmap item.

---

## 1. Executive Summary

**T-Gravity** is an open-source local AI coding agent plugin for **Google Antigravity** powered by **Ollama**. Its primary goal is to let developers run local LLMs (especially compact 4B–8B models on consumer 4–8 GB GPUs, such as `qwen3.5:4b`, `gemma4:e4b`, `qwen3:8b`, and `qwen2.5-coder:7b`) as a real, workspace-sandboxed file-editing agent inside Antigravity with **0 Cloud Quota** spent.

### Core Value Proposition
- **True 0-Cloud-Quota Execution:** Intercepts main-chat prompts via Antigravity's `PreInvocation` lifecycle hook (`terminationBehavior: "terminate"`) and runs an embedded **MCP v2 App** side panel whose action tools are strictly isolated to `visibility: ["app"]` so cloud models never see or pay tokens for local work.
- **Built Specifically for Small Local Models (4B–8B):** Local models frequently fail in standard agent loops (runaway `<think>` loops, JSON escaping bugs, indentation errors, blind file overwrites, approval stalling, or re-reading the same file endlessly). T-Gravity wraps the model in a specialized reliability harness designed around real failure modes observed on consumer GPUs.

---

## 2. Tech Stack & Dependencies

| Layer | Technology / Library | Notes |
| :--- | :--- | :--- |
| **Backend Runtime** | Python 3.10+ (tested on 3.12) | Standard library (`ast`, `difflib`, `threading`, `subprocess`, `ctypes`, `pathlib`, `json`, `re`) |
| **MCP Server** | `mcp >= 2.0.0` (`MCPServer`) | Official MCP v2 Python SDK over stdio; serves `ui://t-gravity/app.html` (`text/html;profile=mcp-app`) |
| **HTTP / Streaming** | `httpx >= 0.27.0` | Sync & streaming `/api/chat`, `/api/tags`, `/api/show`, `/api/pull` with active-client abort support |
| **Frontend UI** | TypeScript + Vanilla DOM + CSS | Zero frontend framework (no React/Vue) for instant load & minimal bundle size |
| **MCP App SDK** | `@modelcontextprotocol/ext-apps ^1.0.1` | Host theme/CSS-variable sync, tool calls, optional main-chat context/message bridge |
| **UI Bundler** | `esbuild ^0.25.0` (`ui/buildUi.mjs`) | Compiles `app.ts` + `styles.css` into a single self-contained HTML file (`tGravityApp.html`, ~553 KB) |
| **LLM Backend** | Ollama (local HTTP API, default `http://localhost:11434`) | Native tool calling + JSON/tag fallback extraction |
| **Test Suite** | Python `unittest` + `httpx.MockTransport` | **86 unit & integration tests** running 100% offline against temp workspaces |

---

## 3. Repository Structure

```text
t-gravity/
├── src/
│   ├── engine/
│   │   ├── loop.py                 (~879 lines) Main agent orchestration loop, .tgravity.json verify loop, retries & circuit breakers
│   │   ├── promptBuilder.py        (~366 lines) KV-cache friendly static/dynamic system prompt, workspace snapshot & intent guards
│   │   ├── microStepPlanner.py     (~269 lines) Model-size gating (≤ 9B auto) & Phase-1 micro-step planner
│   │   └── thinkingController.py   (~173 lines) Adaptive sampling, repetition loop detector & Think → Act handoff
│   ├── tools/
│   │   ├── checkpointManager.py    (~630 lines) Copy-on-Write turn checkpoints, Undo/Redo safety backups, chain rewind & FIFO quotas
│   │   ├── repoMapper.py           (~370 lines) Zero-dependency incremental Repo Map (Python AST + JS/TS/HTML/CSS, import centrality, atomic cache)
│   │   ├── editMatcher.py          (~372 lines) 5-stage resilient editFile matcher, line-range replacer & overlap dedupe
│   │   ├── sandbox.py              (~102 lines) Workspace path boundary enforcement, custom ignoreDirs & shell command policies
│   │   └── validators/
│   │       ├── base.py              (~15 lines) Abstract BaseFileValidator contract
│   │       ├── pythonValidator.py  (~169 lines) Python AST validator, logic anti-patterns & over-escaped quote repair
│   │       ├── jsonValidator.py     (~34 lines) JSON syntax validator with line/column errors & atomic rollback
│   │       ├── htmlCssValidator.py (~146 lines) HTML/CSS validator (stdlib HTMLParser, CSS braces/comments, HTML-in-<style> guard)
│   │       └── jsTsValidator.py    (~184 lines) JS/TS validator (`node --check` with ESM `.mjs` handling + TS/TSX/JSX delimiter check)
│   ├── providers/
│   │   ├── base.py                  (~41 lines) Abstract BaseLlmProvider interface (ready for LM Studio / OpenAI-compatible)
│   │   └── ollamaProvider.py       (~641 lines) Ollama HTTP client, streaming, instant abort, /api/show capability & VRAM badges
│   ├── projectConfig.py            (~127 lines) Per-workspace `.tgravity.json` loader & safe override merger
│   ├── hookEntrypoint.py           (~618 lines) Antigravity PreInvocation hook, !local commands, live bridge & ownership guard
│   ├── toolExecutor.py             (~524 lines) Tool coordinator composing WorkspaceSandbox, EditMatcher & ValidatorRegistry
│   ├── taskSessionManager.py       (~523 lines) Thread-safe background tasks, approvals, history persistence & PID liveness guard
│   ├── mcpServer.py                (~367 lines) MCP v2 server, UI resource provider & app-only tool isolation
│   ├── transcriptParser.py         (~256 lines) Reads Antigravity transcript.jsonl, sanitizes wrappers & isolates prose
│   ├── configManager.py            (~234 lines) Atomic JSON config persistence & strict field validation
│   ├── messageRouter.py             (~95 lines) 0-based invocationNum guard, !local / !cloud routing & command parser
│   ├── localAgentEngine.py          (~39 lines) Backward-compatible facade re-exporting src/engine
│   └── ollamaClient.py              (~34 lines) Backward-compatible facade re-exporting src/providers
├── ui/
│   ├── src/
│   │   ├── app.ts                  (~734 lines) Top-level MCP App shell, controls, keyboard shortcuts & polling lifecycle
│   │   ├── streamRenderer.ts       (~335 lines) Flicker-free in-place DOM streaming, persistent <details> & smart scroll
│   │   ├── state.ts                (~136 lines) Shared TypeScript interfaces, defaults & model-badge helpers
│   │   ├── settingsDrawer.ts       (~119 lines) Settings Drawer form state & one-click ollama pull controller
│   │   ├── mcpBridge.ts             (~80 lines) MCP App host connection, theme sync, typed tool calls & main-chat bridge
│   │   └── styles.css              (~392 lines) Native Antigravity dark/light CSS-variable styling
│   ├── buildUi.mjs                  (~51 lines) Single-file HTML bundler via esbuild
│   ├── tsconfig.json                (~12 lines) Strict ES2022 + bundler TS config
│   └── dist/tGravityApp.html       (~553 KB)    Compiled single-file MCP App UI artifact
├── pluginTemplate/
│   ├── plugin.json                              Plugin metadata & suggested prompts
│   ├── hooks.json                               PreInvocation hook template (`timeout: 600`)
│   └── mcp_config.json                          MCP server template (`PLUGIN_DATA`, `PYTHONUTF8=1`)
├── tests/                                       13 test modules (86 passing tests, zero network required)
├── installPlugin.py                 (~74 lines) Renders templates with sys.executable & installs into ~/.gemini/config/plugins/t-gravity
├── docs/
│   └── PROJECT_OVERVIEW.md                      Architecture & technical reference
├── requirements.txt                             mcp>=2.0.0, httpx>=0.27.0
└── README.md                                    GitHub documentation & Thinking-First Model Guide
```

---

## 4. High-Level Architecture

```mermaid
flowchart LR
    User["👤 Developer in Antigravity"] -->|"!local / Local Mode"| Hook["🪝 PreInvocation Hook<br/>(hookEntrypoint.py)"]
    User -->|"Side Panel / Sidebar"| Panel["🖥️ Embedded MCP App<br/>(tGravityApp.html)"]

    Hook -->|"terminate (0 cloud quota)"| ChatUI["💬 Main Antigravity Chat"]
    Hook -->|"Reads recent turns"| Transcript["📜 transcript.jsonl"]
    Hook <-->|"File IPC (liveHookTask.json,<br/>activeHookOwner.json,<br/>cancelHookTask.flag)"| DataDir[("📁 PLUGIN_DATA")]

    Panel <-->|"MCP v2 app-only tools<br/>(250ms–1000ms poll)"| MCP["🔌 mcpServer.py"]
    MCP <--> SessionMgr["🧵 TaskSessionManager"]
    SessionMgr <--> DataDir

    Hook --> Engine["⚙️ LocalAgentEngine"]
    SessionMgr --> Engine
    Engine <-->|"Stream + Instant Abort"| Ollama["🦙 Local Ollama Server"]
    Engine <-->|"Sandboxed Tools + AST Check"| Tools["🛠️ ToolExecutor"]
```

### Cross-Process IPC & Persistence (`PLUGIN_DATA`)
Because Antigravity executes the `PreInvocation` hook as a short-lived subprocess per prompt while the MCP server runs as a persistent process, both share state atomically through `PLUGIN_DATA`:
- `localAiConfig.json` — Shared settings (atomic temp-file + `os.replace`).
- `histories/<workspaceHash>.json` — Per-workspace chat history isolated per project (synced between side panel and main-chat `!local` turns with Windows lock retries + generation counter to block stale writebacks after `Clear`).
- `activeWorkspace.json` — Automatically tracks the active project reported by Antigravity's `PreInvocation` hook (even on cloud turns) plus recent workspaces so the Side Panel's `📁 Workspace` switcher loads the right project's chat history and checkpoints.
- `liveHookTask.json` — Real-time token/tool progress written by `hookEntrypoint.py` so the side panel can display main-chat `!local` turns streaming live token-by-token.
- `activeHookOwner.json` — Ownership record so a newer request (or `Clear`/`Stop`) immediately supersedes and aborts any older lingering/reverted hook process.
- `cancelHookTask.flag` — Side-panel → hook cancel signal watched by a background thread every 350ms to abort blocked Ollama streams immediately.

---

## 5. Implemented Features (What Exists Today)

### A. Routing & Zero-Cloud-Quota Control
- **`invocationNum == 0` Guard:** Never interrupts ongoing cloud tool loops (`invocationNum > 0` passes through untouched).
- **Main Chat Commands:** `!local <prompt>`, `!local on/off`, `!cloud <prompt>`, `!local status`, `!local models`, `!local model <name>`, `!local think on/off/concise/detailed`, `!local microstep auto/on/off`, `!local mode <profile>`, `!local route <mode>`, `!local undo`, `!local checkpoints`, `!local restore <id> [--chain]`, `!local rewind <id>`, `!local map`, `!local help`.
- **MCP Tool Isolation:** Only `openLocalAiPanel` is visible to the host UI; all operational tools (`appGetState`, `appUpdateConfig`, `appPullModel`, `appStartChatTask`, `appPollChatTask`, `appCancelChatTask`, `appResolveApproval`, `appClearHistory`, `appSwitchWorkspace`, `appGetLiveHookTask`, `appRestoreCheckpoint`, `appUndoLatestCheckpoint`, `appListCheckpoints`, `appRestoreCheckpointFile`, `appRewindToCheckpoint`, `askLocalOllama`, `listLocalOllamaModels`) use `visibility: ["app"]`.

### B. Local Agent Reliability Engine (`LocalAgentEngine`)
- **Concise Reasoning (Chain-of-Draft):** Default `thinkingStyle: "concise"` guides models to reason in 4–5 short telegraphic notes instead of long monologues (~2.3× faster in live `qwen3.5:4b` tests); switchable to `"detailed"` anytime.
- **Two-Phase `Think → Act` Pipeline:**
  - Adaptive sampling: lifts `temperature >= 0.55`, `top_p = 0.95`, `repeat_penalty = 1.08` during thinking steps to prevent repetition loops, then restores crisp low coding temperature (`0.2`) for tool execution.
  - Hard thinking caps (`maxThinkingChars: 1200`, `maxThinkingSeconds: 40`) + sentence/paragraph repetition loop detector (`_detectThinkingLoop`) that cleanly hands captured analysis into a deterministic `think=False` action phase.
  - Post-edit summary pass automatically disables thinking (`think=False`) when all edits are already AST-verified.
- **Micro-Step Thinking Loop (`microStepMode`: `auto` | `on` | `off`):**
  - `auto` (default): automatically enabled for compact models (`≤ 9B` parsed from model tag) on complex multi-feature prompts, and skipped on large models (`> 9B`). Users can force `on` for 14B+ models or `off` for 4B–8B models.
  - Phase-1 planner generates 2–3 focused steps using **only** the current workspace disk snapshot + the **new** request (deliberately excluding stale prior history so models do not re-diagnose already-fixed bugs).
  - Phase-2 executes step-by-step with tight thinking budgets and a full-`writeFile` short-circuit so completed rewrites don't trigger redundant re-reads.
- **Small-File `writeFile`-First + Circuit Breakers:**
  - Guides models to prefer `writeFile` for small files (`≤ 180` lines) and `editFile` for large files or 1–3 line fixes.
  - 2-failure `editFile` circuit breaker tells the model to stop retrying `editFile` and switch to `writeFile`.
  - Duplicate `readFile` loop detector nudges the model to edit instead of re-reading unchanged line ranges.
  - Hallucination / approval-stall recovery detects fake diffs, pasted-code-without-tool-call, or unnecessary `"Please approve"` prompts and forces real tool execution (dropping poisoned history on retry).
- **KV-Cache Friendly Prompt Builder (`src/engine/promptBuilder.py`):** Places static agent identity and engineering rules first and dynamic workspace file trees/code snapshots last to maximize Ollama KV-cache prefix reuse across turns.
- **Pluggable Provider & Multi-Language Validator Layers:** `BaseLlmProvider` (`src/providers/base.py`) decouples the agent loop from Ollama (making OpenAI-compatible local servers a single-file addition). `ValidatorRegistry` (`src/tools/validators/`) validates `.py` (AST + anti-patterns + over-escaped quote repair), `.json`, `.html`/`.htm`/`.css` (HTMLParser + CSS `{}` / `/* */` balance + HTML-inside-`<style>` guard), and `.js`/`.mjs`/`.cjs`/`.ts`/`.tsx`/`.jsx` (`node --check` with ESM `.mjs` support + quote/comment-aware delimiter checks) with atomic syntax rollback.
- **Per-Project `.tgravity.json` & Self-Testing Verification Loop (`src/projectConfig.py` + `src/engine/loop.py`):** Workspaces can drop an optional `.tgravity.json` to override `model`, `thinkingStyle`, `microStepMode`, `contextLength`, `temperature`, `ignoreDirs`, per-language `validators`, and `verify` (`commands`, `timeoutSeconds`, `maxAutoFixRetries`). After file edits, T-Gravity automatically runs configured test/lint/typecheck commands (guarded by `WorkspaceSandbox.findBlockedCommandPattern`) and feeds failures back to the local model for automatic self-repair.
- **Turn-Level Checkpoints, Chain Time Travel & Per-File Restore (`src/tools/checkpointManager.py`):** Lazy Copy-on-Write snapshots captured before first file modification per turn (`status: "in_progress"` persisted immediately to survive hard kills; no-op/syntax-rollback checkpoints auto-pruned). Supports one-click Side Panel `↩️ Revert` / `↪️ Redo`, per-file `↩️ Restore file` buttons, a header `📌 History` Checkpoint Timeline Drawer with multi-turn `⏪ Rewind here` + optional `Also rewind chat` truncation, and `!local undo`, `!local checkpoints`, `!local restore <id> [--chain]`, `!local rewind <id>` with SHA-256 manual-edit protection, automatic `redo_safety` backups (`sourceCheckpointId` tracking), 10 MB blob cap, shell side-effect warnings, and separate FIFO quotas (20 turns / 5 redo backups).
- **Zero-Dependency Incremental Repo Map (`src/tools/repoMapper.py`):** Automatically activates on multi-file workspaces (`> 3` files or `> 4,500` chars) with 0 extra VRAM. Extracts Python AST outlines (`[Lstart-Lend]` classes/methods/functions) and JS/TS/HTML/CSS structural outlines, respects `.gitignore` (`git -c core.quotepath=false ls-files -z` + fallback walk), skips `> 200 KB`/minified bundles, prioritizes source dirs under a 500-file cap, ranks by local import centrality, freezes once per turn inside `messages[0]` (shared with `MicroStepPlanner`, preserving Ollama KV-cache), persists atomically with `schemaVersion` + `mtime/size` caching, and supports `.tgravity.json` `repoMap` overrides + `!local map`.

### C. Workspace-Sandboxed Tools & Self-Healing (`ToolExecutor`)
- **5 Tools:** `readFile` (numbered lines), `listDirectory`, `searchFiles` (regex/text, skips `.git`/`node_modules`/`__pycache__`), `writeFile`, `editFile`, `runCommand`.
- **3 Permission Profiles:** `chatOnly` (no tools), `safeEdit` (workspace files + read-only safe commands auto-run; other commands require interactive UI approval), `fullAgent` (all workspace tools + shell except destructive blacklist like `rm -rf`, `format`, `shutdown`, etc.).
- **5-Stage Resilient `editFile`:**
  1. Exact substring match (with mid-line multi-line auto-reindent).
  2. Trailing-whitespace & CRLF-insensitive line match.
  3. Leading-indentation-insensitive match (with automatic block reindent).
  4. Whitespace-collapsed & blank-line-tolerant unique match.
  5. High-confidence unique fuzzy block match (`difflib.SequenceMatcher >= 0.84` + `>= 0.08` uniqueness margin) + optional 1-based `startLine`/`endLine` replacement mode.
- **Self-Healing Guards:**
  - Boundary overlap deduplication (`_dedupeBoundaryOverlap`) removes accidentally repeated prefix/suffix lines in `editFile` replacements.
  - Automatic stripping of copied `1: ` line-number prefixes.
  - Double-escaped `\n`/`\t` unescaping + AST-verified over-escaped quote repair (`sticky=\"nsew\"` → `sticky="nsew"` only when it converts broken Python into valid AST).
  - Read-before-overwrite guard for existing files + GUI scope-regression warning (flags accidental removal of `tkinter`/`PyQt` etc.).
  - Interactive GUI/stdin command bypass (`python app.py` with `mainloop()` or `input()` is skipped safely instead of hanging).
  - **Atomic Python AST Validation & Rollback:** Rejects `editFile` or existing-file `writeFile` if syntax breaks (preserving the valid file on disk with a numbered error preview); flags unused variables, immediate GUI callback anti-patterns (`command=self.fn()`), and `ast.literal_eval()` on arithmetic.

### D. Model Intelligence & Side Panel UI
- **Auto-Detected Model Badges (`OllamaClient`):** Queries `/api/show` (cached per model, with family-name heuristic fallback including `qwen3`, `gemma4`, `deepseek-r1`, etc.) to show `🧠 Thinking`, `🛠️ Tools`, and GPU VRAM tiers (`⚡ 4-6 GB GPU`, `⚡ 6-8 GB GPU`, `⚡ 12+ GB GPU`).
- **Thinking-First UX:** Models sorted Thinking-First in `!local models` and the UI dropdown; one-click `ollama pull` presets in Settings Drawer.
- **Flicker-Free Embedded Side Panel (`ui/src/app.ts`):**
  - Native Antigravity dark/light theme sync via host CSS variables.
  - In-place DOM updates during 250ms streaming (never destroys open `<details>` boxes, preserves text selection, independent scrollable `.thinkingBody`, sticky-bottom auto-scroll that yields immediately when the user scrolls up).
  - Instant `Stop` (aborts in-flight `httpx.Client` sockets immediately even during Ollama prefill) and atomic `Clear` (with `pollSessionNonce` + backend `_historyGeneration` + `_dismissedHookTaskIds` + OS PID liveness check `_isPidAlive`).
  - Seamless handoff when a newer main-chat hook supersedes an older one (eliminates `"Task not found"` poll errors).
  - **Live Telemetry & GPU/Context Bar:** Displays real-time generation speed (`tok/s` from Ollama `eval_count`/`eval_duration`), context window fill percentage (`used / num_ctx` with color-coded progress bar), and live GPU VRAM vs. CPU RAM offload status from Ollama `/api/ps` (`100% GPU`, `X% GPU / Y% CPU`, `100% CPU`, or `VRAM idle`).
  - Keyboard shortcuts (`Enter`, `Shift+Enter`, `Ctrl+Enter`, `Esc`, `Ctrl+L`) and host bridge buttons (`Attach to Main Chat`, `Send to Main Chat`).

---

## 6. What Is NOT Implemented Yet (Current Gaps & Limitations)

Be aware of these real gaps when proposing improvements:

1. **`smartAuto` Routing Mode Is a Stub:**
   - `MessageRouter.evaluateSmartAutoRoute()` currently always returns `"passToCloud"`. There is no actual complexity/intent classifier deciding what stays local vs. escalates to cloud.
2. **Ollama-Only Provider Implementation:**
   - `BaseLlmProvider` is now in place (`src/providers/base.py`), but only `OllamaProvider` is implemented so far. OpenAI-compatible local servers (LM Studio, `llama-server`, vLLM, Jan) still need an `OpenAICompatibleProvider` implementation.
3. **No Query-Aware BM25 Focus Section in Repo Map Yet (Phase 2):**
   - Phase 1 Repo Map (static import-ranked AST/structural outline with disk cache and KV-cache freeze) is now live; Phase 2 (query-aware BM25 with `camelCase`/`snake_case` splitting and TR-EN fallback weighting) remains next.
4. **File-Based Polling IPC (Hook ↔ Side Panel):**
   - Cross-process live streaming uses `liveHookTask.json` polled every 250ms–1000ms. While hardened with Windows `os.replace` retries, PID checks, and ownership files, a local named pipe / localhost WebSocket / SSE or SQLite WAL could be cleaner and lower-latency.
5. **No Optional Git Diff / Status Bridge Yet:**
   - Copy-on-Write single-turn checkpoints, per-file selective restore, and multi-turn chain rewind (Time Travel) are all implemented with zero Git dependency; optional Git status/diff badges remain for Phase 3.
6. **No Vision / Image Input in Side Panel:**
   - Although `/api/show` detects `vision` capability, the UI does not yet support pasting/attaching screenshots or images.
