# Message router and extensible smart-routing hook for T-Gravity
import re
from typing import Any

from src.configManager import VALID_MICRO_STEP_MODES, VALID_PERMISSION_MODES, VALID_ROUTING_MODES

USER_REQUEST_RE = re.compile(r"<USER_REQUEST>\s*(.*?)\s*</USER_REQUEST>", re.DOTALL)


class MessageRouter:
    """Decides whether an incoming chat prompt routes to cloud or local Ollama execution."""

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = dict(config or {})

    def _cleanRawUserInput(self, rawUserInput: str) -> str:
        """Removes optional Antigravity XML wrappers from the raw prompt string."""
        text = (rawUserInput or "").strip()
        if not text:
            return ""
        match = USER_REQUEST_RE.search(text)
        if match:
            return match.group(1).strip()
        return text

    def evaluateSmartAutoRoute(self, cleanPrompt: str) -> str:
        """
        Extension hook for future automatic smart routing (smartAuto).
        A lightweight classifier can be plugged in here later to return 'runLocal'
        for simple tasks and 'passToCloud' for complex multi-file workflows.
        In v1 this safely defaults to 'passToCloud'.
        """
        _ = cleanPrompt
        return "passToCloud"

    def parseRouteDecision(self, rawUserInput: str, invocationNum: int = 0) -> dict[str, Any]:
        """Evaluates user input and 0-based invocationNum to return a routing decision."""
        # CRITICAL GUARD: Antigravity starts invocationNum at 0 for each user turn.
        # 0 is the initial prompt; > 0 belongs to an active cloud tool loop and must never be interrupted.
        if int(invocationNum) > 0:
            return {"action": "passToCloud", "prompt": "", "reason": "Ongoing cloud step"}

        cleanText = self._cleanRawUserInput(rawUserInput)
        if not cleanText:
            return {"action": "passToCloud", "prompt": "", "reason": "Empty input"}

        lowerText = cleanText.lower()

        # One-shot escape hatch to cloud while persistent Local Mode is enabled
        if lowerText == "!cloud":
            return {"action": "passToCloud", "prompt": "", "reason": "Cloud escape command"}
        if lowerText.startswith("!cloud "):
            cloudPrompt = cleanText[7:].strip()
            return {"action": "passToCloud", "prompt": cloudPrompt, "reason": "Cloud escape prefix"}

        # '!local' control commands and one-shot local routing
        if lowerText == "!local" or lowerText.startswith("!local "):
            remainder = cleanText[6:].strip()
            if not remainder or remainder.lower() == "help":
                return {"action": "command", "command": "help", "arg": ""}

            parts = remainder.split(None, 1)
            subCmd = parts[0].lower()
            subArg = parts[1].strip() if len(parts) > 1 else ""

            if subCmd in ("on", "off", "status", "models", "undo", "checkpoints", "map"):
                return {"action": "command", "command": subCmd, "arg": subArg}

            if subCmd in ("restore", "rewind"):
                return {"action": "command", "command": subCmd, "arg": subArg}

            if subCmd == "model":
                return {"action": "command", "command": "model", "arg": subArg}

            if subCmd == "mode":
                return {"action": "command", "command": "mode", "arg": subArg}

            if subCmd == "route":
                return {"action": "command", "command": "route", "arg": subArg}

            if subCmd == "think" and subArg.lower() in ("on", "off", "concise", "detailed", ""):
                return {"action": "command", "command": "think", "arg": subArg.lower()}

            if subCmd in ("microstep", "microsteps"):
                return {"action": "command", "command": "microstep", "arg": subArg.lower()}

            return {"action": "runLocal", "prompt": remainder, "reason": "One-shot !local prefix"}

        # Persistent Local Mode or routingMode checks
        isLocalEnabled = bool(self.config.get("isLocalModeEnabled", False))
        routingMode = str(self.config.get("routingMode") or "manual")

        if isLocalEnabled or routingMode == "alwaysLocal":
            return {"action": "runLocal", "prompt": cleanText, "reason": "Persistent local mode active"}

        if routingMode == "smartAuto":
            autoAction = self.evaluateSmartAutoRoute(cleanText)
            if autoAction == "runLocal":
                return {"action": "runLocal", "prompt": cleanText, "reason": "Smart auto route"}

        return {"action": "passToCloud", "prompt": cleanText, "reason": "Standard cloud flow"}

    def getHelpMarkdown(self) -> str:
        """Returns the Markdown command reference displayed to the user in chat."""
        modesText = ", ".join(f"`{m}`" for m in VALID_PERMISSION_MODES)
        routesText = ", ".join(f"`{r}`" for r in VALID_ROUTING_MODES)
        microModesText = ", ".join(f"`{m}`" for m in VALID_MICRO_STEP_MODES)
        return (
            "### 🤖 T-Gravity (Local Ollama) Commands\n\n"
            "- `!local <prompt>` — Routes only this prompt to your local Ollama model (**0 cloud quota**).\n"
            "- `!local on` / `!local off` — Enables or disables persistent Local Mode.\n"
            "- `!cloud <prompt>` — Sends a single message to the cloud model while Local Mode is on.\n"
            "- `!local status` — Shows Ollama connection status, active model, and current settings.\n"
            "- `!local models` — Lists locally installed Ollama models.\n"
            "- `!local model <name>` — Switches the active local model (e.g., `!local model qwen3.5:4b`).\n"
            "- `!local think on` / `off` / `concise` / `detailed` — Toggles reasoning (`thinking`) or switches between Chain-of-Draft (`concise`) and `detailed` style.\n"
            f"- `!local microstep <mode>` — Controls Micro-Step Thinking Loop ({microModesText}; `auto` enables it for ≤ 9B models).\n"
            f"- `!local mode <profile>` — Changes permission profile ({modesText}).\n"
            f"- `!local route <mode>` — Changes routing mode ({routesText}).\n"
            "- `!local undo` — Reverts the most recent local AI turn's file changes (creates an automatic Redo backup).\n"
            "- `!local checkpoints` — Lists saved workspace checkpoints and Redo backups.\n"
            "- `!local restore <id>` — Restores a specific checkpoint or Redo backup ID (add `--chain` to rewind newer turns too).\n"
            "- `!local rewind <id>` — Chain-rewinds that turn and all newer turns in reverse chronological order.\n"
            "- `!local map` — Displays the cached Repository Map (symbols, line ranges, and token budget) for the active workspace.\n"
            "- `!local help` — Shows this command guide.\n\n"
            "💡 **Tip:** For live token streaming, one-click model pulls, and interactive command approvals, "
            "open **🤖 T-Gravity** from the side pane `+` menu or left sidebar."
        )
