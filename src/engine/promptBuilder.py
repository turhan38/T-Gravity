# KV-cache friendly system prompt builder, workspace snapshot collector, and intent guards
import re
from pathlib import Path
from typing import Any

from src.configManager import DEFAULT_MODEL_NAME, DEFAULT_THINKING_STYLE
from src.tools.sandbox import IGNORED_SEARCH_DIRS

POISON_RESPONSE_TOKENS = (
    "<SYSTEM_MESSAGE>",
    "</SYSTEM_MESSAGE>",
    "The following system message was injected",
    "Local Tools Used:",
    "Kullanılan Yerel Araçlar:",
    "T-Gravity Local Response",
    "Yerel AI Yanıtı",
)

FILE_EDIT_PROMPT_KEYWORDS = (
    "fix",
    "edit",
    "update",
    "create",
    "write",
    "save",
    "set",
    "modify",
    "change",
    "refactor",
    "implement",
    "patch",
    "rewrite",
    "düzelt",
    "duzelt",
    "değiştir",
    "degistir",
    "güncelle",
    "guncelle",
    "oluştur",
    "olustur",
    "kaydet",
    "ekle",
    "hataları",
    "hatalari",
    "hatayı",
    "hatayi",
    "çalışmıyor",
    "calismiyor",
    "traceback",
    "geliştir",
    "gelistir",
    "yapalım",
    "yapalim",
    "tasarla",
    "arayüz",
    "arayuz",
    "modern",
    "onay",
    "evet",
    "tamam",
    "uygula",
    "devam",
    "proceed",
    "apply",
    "confirm",
    "approve",
)

UNNECESSARY_APPROVAL_STALL_PHRASES = (
    "lütfen onaylayın",
    "lutfen onaylayin",
    "onayınızı bekliyorum",
    "onayinizi bekliyorum",
    "onay verin",
    "onaylar mısınız",
    "please approve",
    "please confirm",
    "waiting for your approval",
    "editfile fonksiyonunu kullanacağım",
    "writefile fonksiyonunu kullanacağım",
    "dosyasını düzenleyeceğim",
    "dosyasini duzenleyecegim",
)

WORKSPACE_CODE_EXTENSIONS = {".py", ".js", ".ts", ".tsx", ".jsx", ".html", ".css"}

FENCED_BLOCK_PATTERN = re.compile(r"```.*?```", re.DOTALL)
TARGET_FILE_NAME_PATTERN = re.compile(
    r"\b[\w\-]+\.(?:py|js|ts|tsx|jsx|json|md|txt|html|css|yaml|yml|toml|sh|bat|ps1)\b",
    re.IGNORECASE,
)
EXPLICIT_FILE_TARGET_WORDS = ("dosya", "file", "kaydet", "save", "create ", "oluştur", "olustur", "write to")
CHAT_ONLY_SNIPPET_PHRASES = ("ve ver", "bana ver", "yazıp ver", "yazip ver", "kodunu ver", "show me the code")
CODE_LINE_PREFIXES = (
    "import ",
    "from ",
    "def ",
    "class ",
    "try:",
    "except",
    "for ",
    "while ",
    "if ",
    "elif ",
    "else:",
    "return ",
    "root.",
    "btn.",
    "tk.",
)

FAKE_COMPLETION_CLAIM_KEYWORDS = (
    "fixed",
    "updated",
    "saved",
    "created",
    "modified",
    "changed",
    "applied",
    "düzelttim",
    "duzelttim",
    "düzeltildi",
    "duzeltildi",
    "düzeltmeleri",
    "duzeltmeleri",
    "güncelledim",
    "guncelledim",
    "güncellendi",
    "guncellendi",
    "güncellenmiş",
    "guncellenmis",
    "kaydettim",
    "oluşturdum",
    "olusturdum",
    "değiştirdim",
    "degistirdim",
    "artık çalışan",
    "artik calisan",
    "yapılan düzeltmeler",
    "yapilan duzeltmeler",
    "işlemi düzeltiyorum",
    "islemi duzeltiyorum",
)


class PromptBuilder:
    """Builds KV-cache friendly system prompts (static rules first, dynamic workspace state last) and checks intent."""

    def buildWorkspaceOverview(self, workspaceRoot: Path, maxItems: int = 40) -> str:
        """Builds a compact top-level directory tree of the active workspace."""
        try:
            if not workspaceRoot.exists() or not workspaceRoot.is_dir():
                return "(Directory could not be read)"

            items: list[str] = []
            topEntries = sorted(workspaceRoot.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
            for entry in topEntries:
                if entry.name in IGNORED_SEARCH_DIRS:
                    continue
                if len(items) >= maxItems:
                    items.append("... (more files)")
                    break
                if entry.is_dir():
                    items.append(f"📁 {entry.name}/")
                    try:
                        subEntries = sorted(entry.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
                        for subEntry in subEntries[:8]:
                            if subEntry.name in IGNORED_SEARCH_DIRS:
                                continue
                            if len(items) >= maxItems:
                                break
                            prefix = "📁" if subEntry.is_dir() else "📄"
                            items.append(f"  {prefix} {entry.name}/{subEntry.name}")
                    except Exception:
                        pass
                else:
                    items.append(f"📄 {entry.name}")

            return "\n".join(items) if items else "(Workspace is currently empty)"
        except Exception:
            return "(Failed to list workspace)"

    def collectWorkspaceCodeSnapshot(
        self,
        workspaceRoot: Path,
        maxFiles: int = 3,
        maxTotalChars: int = 4500,
    ) -> tuple[str, set[Path]]:
        """Reads small workspace code files upfront so models evolve existing code instead of rewriting from scratch."""
        try:
            if not workspaceRoot.exists() or not workspaceRoot.is_dir():
                return ("", set())

            codeFiles = [
                entry
                for entry in sorted(workspaceRoot.iterdir(), key=lambda p: p.name.lower())
                if entry.is_file()
                and entry.name not in IGNORED_SEARCH_DIRS
                and entry.suffix.lower() in WORKSPACE_CODE_EXTENSIONS
            ]
            if not codeFiles or len(codeFiles) > maxFiles:
                return ("", set())

            snapshotBlocks: list[str] = []
            inspectedPaths: set[Path] = set()
            totalChars = 0

            for filePath in codeFiles:
                contentText = filePath.read_text(encoding="utf-8", errors="replace")
                if not contentText.strip():
                    continue
                totalChars += len(contentText)
                if totalChars > maxTotalChars:
                    return ("", set())
                lineCount = len(contentText.splitlines())
                snapshotBlocks.append(f"--- {filePath.name} ({lineCount} lines) ---\n{contentText.rstrip()}")
                inspectedPaths.add(filePath.resolve())

            if not snapshotBlocks:
                return ("", set())
            return ("\n\n".join(snapshotBlocks), inspectedPaths)
        except Exception:
            return ("", set())

    def buildSystemPrompt(
        self,
        workspacePath: str,
        permissionMode: str,
        modelName: str = "",
        codeSnapshot: str = "",
        thinkingStyle: str = DEFAULT_THINKING_STYLE,
        repoMapText: str = "",
    ) -> str:
        """Builds a KV-cache friendly system prompt: static rules first, dynamic workspace snapshot last."""
        effectiveWorkspace = (workspacePath or "").strip() or "(Not specified - current working directory)"
        effectiveModel = (modelName or DEFAULT_MODEL_NAME).strip()
        workspaceTree = self.buildWorkspaceOverview(Path(effectiveWorkspace)) if workspacePath else "(None)"

        modeDescriptionMap = {
            "chatOnly": "Chat-only mode is active; file and shell tools are disabled.",
            "safeEdit": (
                "Safe edit mode is active: you can read files (`readFile`), search (`searchFiles`), "
                "write new files (`writeFile`), edit files (`editFile`), and run safe read-only commands."
            ),
            "fullAgent": (
                "Full agent mode is active: all workspace file tools and shell commands (`runCommand`) "
                "are enabled except blocked destructive patterns."
            ),
        }
        modeNote = modeDescriptionMap.get(permissionMode, modeDescriptionMap["safeEdit"])
        snapshotSection = (
            f"\nCurrent Workspace Code Snapshot (Ground Truth on Disk — Preserve & Evolve Incrementally):\n{codeSnapshot}\n"
            if codeSnapshot
            else ""
        )

        conciseThinkingRule = (
            "\n11. Concise Reasoning (Chain-of-Draft): Keep internal thinking brief, telegraphic, and bullet-like "
            "(at most 4-5 short technical notes: root cause -> exact lines/functions -> concrete edit). "
            "NEVER write long narrative monologues, never restate unchanged code line-by-line, and stop thinking "
            "immediately once the edit is clear to invoke the tool."
            if (thinkingStyle or DEFAULT_THINKING_STYLE).strip().lower() == "concise"
            else ""
        )

        # Static prefix (high KV-cache reuse across turns)
        staticPrefix = (
            f"You are T-Gravity, a local AI software engineering agent running `{effectiveModel}` via Ollama inside Antigravity.\n"
            f"If the user asks which model you are using, explicitly answer `{effectiveModel}` running locally on Ollama.\n"
            f"Permission Profile: {permissionMode} — {modeNote}\n\n"
            "Strict Engineering Rules:\n"
            "1. Respond in the user's language (defaulting to clear, concise English) unless asked otherwise.\n"
            "2. Whenever creating or modifying a file (outside chatOnly mode), call `writeFile` or `editFile` DIRECTLY — do NOT paste the full file in a markdown code block before or after your tool call (the UI renders diffs automatically). For small files (<= 180 lines), prefer `writeFile` with the COMPLETE updated file (preserving all existing features) to avoid indentation/snippet mismatch errors; use `editFile` for tiny 1-3 line fixes or large files (> 180 lines). Never include '1: ' line numbers inside tool arguments.\n"
            "3. Before editing an existing file, inspect it first using `readFile`.\n"
            "4. If `writeFile` or `editFile` returns `validation.isValid == false` (syntax error) or `validation.warnings` (unused variable / likely logic bug), fix the file via `writeFile` or `editFile` before giving your final reply.\n"
            "5. Double-check that every conditional branch computes and outputs the right result.\n"
            "6. In your final response, ONLY mention exact file names and contents you actually created or observed; never fabricate file names or outputs.\n"
            "7. Never output <SYSTEM_MESSAGE>, 'PreInvocation hook', 'Local Tools Used', or fabricated diff blocks in your response.\n"
            "8. NEVER ask the user for confirmation or approval ('Lütfen onaylayın' / 'Please approve') before calling `readFile`, `writeFile`, or `editFile`. File tools NEVER require approval — execute them immediately in this turn!\n"
            "9. When extending or improving existing code, treat the current file on disk as the single source of truth: preserve all existing features, UI framework (e.g. tkinter), and structure, and build improvements incrementally instead of rewriting an unrelated script from scratch.\n"
            "10. Earlier conversation turns are ALREADY COMPLETED history — the files currently on disk ALREADY include all prior edits. NEVER re-check, re-diagnose, or redo previous requests; focus STRICTLY on the NEW latest user request."
            f"{conciseThinkingRule}"
        )

        # Dynamic suffix (changes as workspace files evolve)
        repoMapSection = ""
        if not codeSnapshot and repoMapText:
            repoMapSection = (
                "\n\nRepository Map (Frozen for This Turn — Use `[Lstart-Lend]` line ranges with `readFile`):\n"
                f"{repoMapText}"
            )

        dynamicSuffix = (
            f"\n\nActive Workspace: {effectiveWorkspace}\n"
            f"Current Workspace Files:\n{workspaceTree}"
            f"{snapshotSection}"
            f"{repoMapSection}"
        )
        return staticPrefix + dynamicSuffix

    def extractUserInstructionText(self, userPrompt: str) -> str:
        """Strips fenced code blocks and pasted code lines so intent checks only inspect natural-language instructions."""
        strippedPrompt = FENCED_BLOCK_PATTERN.sub(" ", userPrompt or "")
        keptLines: list[str] = []
        for rawLine in strippedPrompt.splitlines():
            trimmedLine = rawLine.strip()
            if not trimmedLine:
                continue
            if trimmedLine.startswith("#") or trimmedLine.startswith(CODE_LINE_PREFIXES):
                continue
            if " = tk." in trimmedLine or ".grid(" in trimmedLine or ".pack(" in trimmedLine:
                continue
            keptLines.append(trimmedLine)
        return " ".join(keptLines).lower()

    def promptRequestsFileModification(
        self,
        userPrompt: str,
        workspaceHasCodeFiles: bool = False,
        readAnyFileThisTurn: bool = False,
    ) -> bool:
        """Checks whether the user instruction asks to modify, fix, extend, or confirm editing a file."""
        instructionText = self.extractUserInstructionText(userPrompt)
        if (
            any(phrase in instructionText for phrase in CHAT_ONLY_SNIPPET_PHRASES)
            and "kaydet" not in instructionText
            and "save" not in instructionText
            and not TARGET_FILE_NAME_PATTERN.search(instructionText)
        ):
            return False

        if not any(keyword in instructionText for keyword in FILE_EDIT_PROMPT_KEYWORDS):
            return False

        hasExplicitTarget = bool(TARGET_FILE_NAME_PATTERN.search(instructionText)) or any(
            word in instructionText for word in EXPLICIT_FILE_TARGET_WORDS
        )
        return bool(hasExplicitTarget or workspaceHasCodeFiles or readAnyFileThisTurn)

    def shouldSkipToolsForSnippetPrompt(self, userPrompt: str) -> bool:
        """Skips heavy workspace tool schemas when the user pastes multi-line code and asks for an in-chat snippet."""
        rawPrompt = userPrompt or ""
        return (
            rawPrompt.count("\n") >= 6
            and not self.promptRequestsFileModification(rawPrompt)
            and any(phrase in rawPrompt.lower() for phrase in CHAT_ONLY_SNIPPET_PHRASES)
        )

    def replyClaimsOrDumpsEdit(self, replyText: str) -> bool:
        """Checks whether a reply claims an edit was made or dumps a multi-line code block instead of editing."""
        lowerReply = (replyText or "").lower()
        if any(keyword in lowerReply for keyword in FAKE_COMPLETION_CLAIM_KEYWORDS):
            return True

        fenceSegments = (replyText or "").split("```")
        for idx in range(1, len(fenceSegments), 2):
            if fenceSegments[idx].count("\n") >= 4:
                return True

        return False

    def stripPoisonTokens(self, text: str) -> str:
        """Removes echoed hook/wrapper lines and poison tokens from a model reply."""
        if not text:
            return ""
        keptLines: list[str] = []
        for line in text.splitlines():
            if any(token in line for token in POISON_RESPONSE_TOKENS):
                continue
            keptLines.append(line)
        cleaned = "\n".join(keptLines)
        for token in POISON_RESPONSE_TOKENS:
            cleaned = cleaned.replace(token, "")
        return cleaned.strip()

    def needsToolExecutionRetry(
        self,
        userPrompt: str,
        replyText: str,
        changedFiles: list[dict[str, Any]],
        workspaceHasCodeFiles: bool = False,
        readAnyFileThisTurn: bool = False,
        hadFailedEditThisTurn: bool = False,
    ) -> bool:
        """Detects hook-wrapper imitation, unnecessary approval stalls, failed-edit give-ups, or fake edits."""
        if not changedFiles and hadFailedEditThisTurn:
            return True

        text = (replyText or "").strip()
        if not text:
            return False

        if any(token in text for token in POISON_RESPONSE_TOKENS):
            return True

        if not changedFiles and any(phrase in text.lower() for phrase in UNNECESSARY_APPROVAL_STALL_PHRASES):
            return True

        if not changedFiles and ("```diff" in text or "Modified Files:" in text or "Değiştirilen Dosyalar:" in text):
            return True

        if (
            not changedFiles
            and self.promptRequestsFileModification(
                userPrompt,
                workspaceHasCodeFiles=workspaceHasCodeFiles,
                readAnyFileThisTurn=readAnyFileThisTurn,
            )
            and self.replyClaimsOrDumpsEdit(text)
        ):
            return True

        return False
