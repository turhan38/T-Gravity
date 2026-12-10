<div align="center">

# 🤖 T-Gravity

### Local Ollama AI Agent Plugin for Antigravity — **0 Cloud Quota**

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Node.js 20+](https://img.shields.io/badge/Node.js-20%2B-339933?logo=nodedotjs&logoColor=white)](https://nodejs.org/)
[![MCP v2](https://img.shields.io/badge/MCP-v2%20App-6366F1)](https://modelcontextprotocol.io/)
[![Ollama](https://img.shields.io/badge/Ollama-Local%20LLM-000000?logo=ollama&logoColor=white)](https://ollama.com/)
[![Cloud Quota](https://img.shields.io/badge/Cloud%20Quota-0%20Tokens-16A34A)](#-why-t-gravity)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

*Run local Ollama models directly inside Antigravity as a full file-editing, AST-verified coding agent — via both the main chat (`!local`) and a live streaming side panel.*

[Features](#-features) · [Architecture](#-architecture) · [Quick Start](#-quick-start) · [Commands](#-main-chat-commands) · [Models](#-thinking-first-model-guide) · [Tests](#-running-tests)

</div>

---

## 🎯 Why T-Gravity?

Antigravity does not ship with built-in local LLM support. When cloud quotas run low — or when you want to handle everyday coding, refactoring, file inspection, and scripting privately on your own GPU — you shouldn't have to leave your editor or lose your conversation history.

**T-Gravity** bridges Antigravity and **Ollama** using Antigravity's official **Lifecycle Hook (`PreInvocation`)** and **MCP v2 App** APIs:

- **True 0-Quota Execution:** Prompts routed through `!local`, persistent Local Mode, or the side panel never touch cloud LLMs (`terminationBehavior: "terminate"` + app-only MCP tool isolation).
- **Zero Context Loss:** Automatically reads Antigravity's `transcript.jsonl` so your local model picks up right where the cloud model left off.
- **Not Just Chat — A Real Coding Agent:** Equipped with workspace-sandboxed file, search, diff, and shell tools plus **automatic Python AST self-verification**.

---

## 🏗️ Architecture

```mermaid
flowchart LR
    User["👤 Developer in Antigravity"] -->|"!local / Local Mode"| Hook["🪝 PreInvocation Hook<br/>(hookEntrypoint.py)"]
    User -->|"Side Panel / Sidebar"| Panel["🖥️ Embedded MCP App<br/>(tGravityApp.html)"]

    Hook -->|"terminate (0 cloud tokens)"| ChatUI["💬 Main Antigravity Chat"]
    Hook -->|"Reads prior turns"| Transcript["📜 transcript.jsonl"]

    Hook --> Engine["⚙️ LocalAgentEngine<br/>(16K num_ctx · temp 0.2)"]
    Panel -->|"Live streaming + approvals"| SessionMgr["🧵 TaskSessionManager"]
    SessionMgr --> Engine

    Engine <-->|"Chat + Tool Calls"| Ollama["🦙 Local Ollama Server"]
    Engine <-->|"Sandboxed Tools + AST Check"| Tools["🛠️ ToolExecutor<br/>read / write / edit / search / cmd"]
```

---

## ✨ Features

- **🛡️ Zero Cloud Leakage:**
  - `PreInvocation` hook intercepts `invocationNum == 0` prompts and terminates cloud execution cleanly.
  - Action MCP tools are scoped to `visibility: ["app"]` so cloud models cannot spend quota re-inspecting local outputs.
- **🖥️ Embedded MCP App Side Panel (`🤖 T-Gravity`):**
  - Native Antigravity dark/light theme integration via host CSS variables.
  - Real-time token streaming, reasoning (`thinking`) toggle, tool step logs, and unified diff viewer.
  - Interactive **✅ Approve / ❌ Reject** prompts for shell commands in `safeEdit` mode.
  - **Live Telemetry & GPU/Context Bar:** Real-time generation speed (`tok/s`), context fill progress bar (`used / num_ctx`), and live Ollama `/api/ps` GPU VRAM vs. CPU RAM offload status.
  - **Turn-Level Checkpoints & Timeline Drawer (`📌 History`):** Zero-dependency Copy-on-Write snapshots with one-click `↩️ Revert` / `↪️ Redo`, per-file `↩️ Restore file`, multi-turn `⏪ Rewind here` (with optional chat rewind), SHA-256 manual-edit backup protection, and `!local undo` / `!local checkpoints` / `!local restore` / `!local rewind`.
  - **Zero-Dependency Repo Map (`!local map`):** Automatically maps multi-file projects (`> 3` files) using Python AST and JS/TS/HTML/CSS structural outlines with line ranges (`[Lstart-Lend]`), local import centrality, atomic disk caching, and KV-cache-friendly per-turn freezing.
  - **Per-Workspace Isolation:** Separate chat history, Repo Map cache, and checkpoints per project with a side-panel workspace switcher and `🆕 New / Auto-Detect` safe lock.
  - Built-in **Settings Drawer** with `num_ctx` (`8K` / `16K` / `32K`), `temperature`, Thinking Budget (`maxThinkingChars` / `maxThinkingSeconds`), workspace path, routing mode, and **one-click Thinking-First Ollama model pulling** (`ollama pull`).
  - Automatic model capability & VRAM tier badges (`🧠 Thinking`, `🛠️ Tools`, `⚡ 4–6 GB GPU`) detected via Ollama `/api/show` in both `!local models` and the side-panel model selector.
  - Bridge buttons to attach or forward local results back to the main chat when needed.
- **🧠 Smarter Local Coding (`AST Self-Check`, `Think → Act` & `Micro-Step Loop`):**
  - **Concise Reasoning (Chain-of-Draft) + Two-Phase `Think → Act`:** Guides models to reason in short telegraphic notes (`thinkingStyle: "concise"` default, or `"detailed"` via `!local think detailed`), caps runaway `<think>` loops (`maxThinkingChars`, `maxThinkingSeconds`, and repetition detection) with adaptive thinking-mode sampling (`temperature >= 0.55`), and hands off directly into a deterministic `think=False` coding/tool phase.
  - **Micro-Step Thinking Loop (`auto` / `on` / `off`):** Automatically decomposes multi-feature coding tasks into 2–3 focused micro-steps (`Plan → Apply Step 1 → Apply Step 2 → Verify`) for compact models (`≤ 9B`, such as `qwen3.5:4b`, `qwen3:8b`, `qwen2.5-coder:7b`) while skipping overhead on large models (`14B+`) by default — toggleable anytime via `!local microstep <auto|on|off>` or the side-panel **🧩 Micro** pill (can be disabled on small models or opted in on large models).
  - Configures Ollama with `num_ctx: 16384` and `temperature: 0.2` by default (instead of Ollama's 4K / 1.0 defaults that cause tool-loop amnesia).
  - Automatically runs `ast.parse` on modified `.py` files to catch syntax errors and unused-variable logic bugs, prompting the local model to self-correct before returning.
- **⌨️ Fast Keyboard Shortcuts:**
  - `Enter` — Send prompt (`Shift+Enter` for newline)
  - `Ctrl+Enter` — Send prompt
  - `Esc` — Close Settings drawer or stop an active local task
  - `Ctrl+L` — Focus the prompt input

---

## 📦 Prerequisites

- **Python 3.10+** (`mcp >= 2.0.0`, `httpx >= 0.27.0`)
- **Node.js 20+** (only required to bundle the single-file MCP App HTML UI)
- **Ollama** installed and running ([ollama.com](https://ollama.com)) with at least one tool-capable model

### 🧠 Thinking-First Model Guide

On **4–8 GB consumer GPUs**, compact **native-thinking models** (led by **`gemma4:e4b`** as our primary recommended model, alongside `qwen3.5:4b` and `qwen3:4b`) consistently outperform larger non-thinking coder models (`qwen2.5-coder:7b` / `14b`) for real agentic file editing:

- **Why `gemma4:e4b` is our top pick:** Strong native `<think>` reasoning, reliable multi-language coding (Python, HTML/CSS, JS/TS), native tool calling, and fast local inference on consumer 6–8 GB GPUs.
- **Plan-before-edit accuracy:** Native `<think>` reasoning lets the model inspect the existing code, plan targeted edits, and check edge cases before touching disk — avoiding destructive rewrites and malformed tool calls.
- **Zero runaway thinking:** T-Gravity's two-phase **`Think → Act`** pipeline automatically caps `<think>` loops (`maxThinkingChars` / `maxThinkingSeconds` + repetition detection) and transitions straight into a deterministic `think=False` tool-execution phase.

| Model | GPU VRAM Tier | Capabilities | Recommended `num_ctx` | Best For |
| :--- | :--- | :--- | :---: | :--- |
| **`gemma4:e4b`** *(Default · Recommended)* | **⚡ 6–8 GB GPU** | `🧠 Thinking` `🛠️ Tools` | `16384` | **Primary recommended model** — strong reasoning, clean multi-language edits & fast tool calling |
| **`qwen3.5:4b`** | **⚡ 4–6 GB GPU** | `🧠 Thinking` `🛠️ Tools` | `16384` | Compact high-speed alternative for 4–6 GB VRAM GPUs |
| **`qwen3:4b`** | **⚡ 4–6 GB GPU** | `🧠 Thinking` `🛠️ Tools` | `16384` | Ultra-lightweight thinking model for 4 GB VRAM GPUs |
| **`qwen3:8b`** | **⚡ 6–8 GB GPU** | `🧠 Thinking` `🛠️ Tools` | `8192`–`16384` | Deeper multi-step reasoning on 8 GB+ GPUs (use `8192` ctx on 6 GB cards) |
| **`qwen2.5-coder:7b`** | **⚡ 6–8 GB GPU** | `🛠️ Tools` | `16384` | Fast non-thinking syntax/snippet generation and quick Q&A |
| **`qwen2.5-coder:14b`** | **⚡ 12+ GB GPU** | `🛠️ Tools` | `16384`–`32768` | Heavy multi-file local engineering on 12–16 GB+ GPUs |

> **Tip:** Pull the recommended model with `ollama pull gemma4:e4b` (or click **⚙️ Settings → Pull Model** inside the T-Gravity side panel). Run `!local models` in chat to see live `🧠 Thinking`, `🛠️ Tools`, and `⚡ VRAM` badges auto-detected from your local Ollama server.

---

## 🚀 Quick Start

```bash
# 1. Clone the repository
git clone https://github.com/turhan38/t-gravity.git
cd t-gravity

# 2. Install Python dependencies
pip install -r requirements.txt

# 3. Build the single-file MCP App UI bundle
cd ui
npm install
npm run build
cd ..

# 4. Install T-Gravity into Antigravity (~/.gemini/config/plugins/t-gravity)
python installPlugin.py
```

`installPlugin.py` automatically detects your active Python interpreter (`sys.executable`), renders `hooks.json` and `mcp_config.json` with zero hardcoded paths, and preserves your existing `data/` settings across updates.

> **💡 Switching to a New Project:** Because Antigravity does not pass the active folder path to side-panel MCP Apps until the first chat message, simply type **`!local status`** (**0 Cloud Quota**) in the main chat whenever you open a new project. T-Gravity immediately records the new workspace path and auto-links the side panel to that project's isolated chat history, Repo Map, and checkpoints. You can also select **`🆕 New / Auto-Detect`** in the side-panel workspace dropdown to lock edits until the new project links.

---

## 💬 Main Chat Commands

| Command | Action | Cloud Quota |
| :--- | :--- | :--- |
| `!local <prompt>` | Run a single prompt locally on Ollama | **0 tokens** |
| `!local on` / `!local off` | Enable or disable persistent Local Mode | **0 tokens** |
| `!cloud <prompt>` | One-shot escape to cloud while Local Mode is ON | Cloud |
| `!local status` | Show Ollama status, active model, `num_ctx`, `temperature` & Thinking Budget | **0 tokens** |
| `!local models` | List local Ollama models sorted Thinking-First with capability & VRAM badges | **0 tokens** |
| `!local model <name>` | Switch active local model (e.g. `qwen3.5:4b`) | **0 tokens** |
| `!local think on` / `off` / `concise` / `detailed` | Toggle reasoning (`thinking`) or switch Chain-of-Draft (`concise`) vs `detailed` style | **0 tokens** |
| `!local microstep <mode>` | Control Micro-Step Thinking Loop (`auto` ≤ 9B, `on`, `off`) | **0 tokens** |
| `!local mode <profile>` | Switch permission profile (`chatOnly`, `safeEdit`, `fullAgent`) | **0 tokens** |
| `!local route <mode>` | Switch routing mode (`manual`, `alwaysLocal`, `smartAuto`) | **0 tokens** |
| `!local undo` | Revert the most recent local AI turn's file edits (creates an automatic Redo backup) | **0 tokens** |
| `!local checkpoints` | List saved workspace checkpoints and Redo backups | **0 tokens** |
| `!local restore <id> [--chain]` | Restore a specific checkpoint or Redo backup (`--chain` rewinds newer turns too) | **0 tokens** |
| `!local rewind <id>` | Chain-rewind that turn and all newer active turns in reverse chronological order | **0 tokens** |
| `!local map` | Display the cached Repository Map (symbols, line ranges & token budget) | **0 tokens** |
| `!local help` | Display command reference in chat | **0 tokens** |

---

## 🔐 Permission Profiles

| Profile | File Read / Search | File Write / Edit | Shell Commands |
| :--- | :---: | :---: | :--- |
| `chatOnly` | ❌ | ❌ | ❌ Disabled |
| `safeEdit` *(Default)* | ✅ Workspace only | ✅ Workspace only | Read-only safe commands auto-run; others require side-panel approval |
| `fullAgent` | ✅ Workspace only | ✅ Workspace only | Allowed (destructive system patterns blocked) |

---

## 🧩 Multi-Language Validators & `.tgravity.json`

Every `writeFile` and `editFile` runs an instant (`< 200ms`) post-edit validator with **atomic syntax rollback** for:
- **Python** (`.py`): `ast.parse` + unused variable & GUI anti-pattern checks + over-escaped quote auto-repair
- **JSON** (`.json`): strict `json.loads` with line/column diagnostics
- **HTML & CSS** (`.html`, `.htm`, `.css`): stdlib `HTMLParser`, CSS `{}` / `/* */` balance, and HTML-inside-`<style>` detection
- **JavaScript & TypeScript** (`.js`, `.mjs`, `.cjs`, `.ts`, `.tsx`, `.jsx`): `node --check` (with ESM support) + quote/comment-aware delimiter checks

You can optionally add a `.tgravity.json` file to any project root to override settings per workspace and enable an automatic **Self-Testing Verification Loop** after file edits:

```json
{
  "model": "qwen3:8b",
  "thinkingStyle": "concise",
  "microStepMode": "auto",
  "ignoreDirs": ["dist", "build"],
  "validators": {
    "python": true,
    "json": true,
    "htmlCss": true,
    "javascript": true
  },
  "verify": {
    "enabled": true,
    "commands": ["pytest -q"],
    "timeoutSeconds": 30,
    "maxAutoFixRetries": 2
  }
}
```

When `verify.enabled` is `true`, T-Gravity runs each safe verify command after modifying files; if any check fails, the error output is fed back to the local model so it can fix the issue automatically.

---

## 🧪 Running Tests

All unit and integration tests run without requiring a live Ollama server (using `httpx.MockTransport` and temp workspaces):

```bash
python -m unittest discover -s tests -v
```

---

## 🗺️ Roadmap

- [ ] Complexity-based `smartAuto` routing classifier in `MessageRouter.evaluateSmartAutoRoute()`
- [x] Multi-language validators (Python, JSON, HTML/CSS, JS/TS) & per-project `.tgravity.json` verification loop
- [x] Turn-level Copy-on-Write checkpoints, per-file restore, Checkpoint Timeline Drawer (`⏪ Rewind here` + optional chat rewind), and `!local undo` / `!local checkpoints` / `!local restore` / `!local rewind`
- [x] Zero-dependency incremental Repo Map (Python AST + JS/TS/HTML/CSS outlines, import centrality, atomic cache, `!local map`)
- [ ] Multi-provider local backend support (LM Studio / OpenAI-compatible local endpoints)

---

## 📄 License

Released under the [MIT License](LICENSE).
