// Flicker-free in-place chat stream renderer with persistent <details> state and smart sticky-bottom scrolling
import type { ActiveTaskState, ChatHistoryItem, CheckpointUiState } from "./state";

interface LiveCardDom {
  taskId: string;
  cardEl: HTMLElement;
  headerEl: HTMLElement;
  thinkingDetailsEl: HTMLDetailsElement;
  thinkingBodyEl: HTMLElement;
  replyBodyEl: HTMLElement;
  toolsDetailsEl: HTMLDetailsElement;
  toolsSummaryEl: HTMLElement;
  toolsListEl: HTMLUListElement;
  filesDetailsEl: HTMLDetailsElement;
  filesSummaryEl: HTMLElement;
  filesBodyEl: HTMLElement;
  lastThinkingText: string;
  lastReplyText: string;
  lastToolCount: number;
  lastFileCount: number;
}

export class StreamRenderer {
  private readonly chatStreamEl: HTMLElement;
  private readonly historyContainerEl: HTMLElement;
  private readonly liveContainerEl: HTMLElement;
  private readonly onRestoreCheckpoint?: (checkpointId: string, isRedo: boolean) => void;
  private readonly onRestoreCheckpointFile?: (checkpointId: string, relPath: string) => void;
  private readonly expandedSections = new Map<string, boolean>();
  private autoScrollEnabled = true;
  private renderedHistorySignature = "";
  private liveCardDom: LiveCardDom | null = null;

  constructor(
    chatStreamEl: HTMLElement,
    historyContainerEl: HTMLElement,
    liveContainerEl: HTMLElement,
    onRestoreCheckpoint?: (checkpointId: string, isRedo: boolean) => void,
    onRestoreCheckpointFile?: (checkpointId: string, relPath: string) => void,
  ) {
    this.chatStreamEl = chatStreamEl;
    this.historyContainerEl = historyContainerEl;
    this.liveContainerEl = liveContainerEl;
    this.onRestoreCheckpoint = onRestoreCheckpoint;
    this.onRestoreCheckpointFile = onRestoreCheckpointFile;

    // Respect manual scrolling: only auto-scroll while user stays near the bottom
    this.chatStreamEl.addEventListener("scroll", () => {
      const distanceFromBottom =
        this.chatStreamEl.scrollHeight - this.chatStreamEl.scrollTop - this.chatStreamEl.clientHeight;
      this.autoScrollEnabled = distanceFromBottom <= 48;
    });
  }

  public enableAutoScroll(): void {
    this.autoScrollEnabled = true;
  }

  public resetAll(): void {
    this.liveCardDom = null;
    this.liveContainerEl.innerHTML = "";
    this.expandedSections.clear();
    this.renderedHistorySignature = "";
    this.autoScrollEnabled = true;
  }

  public invalidateHistory(): void {
    this.renderedHistorySignature = "";
  }

  public transferLiveExpandedState(completedTaskId: string, history: ChatHistoryItem[]): void {
    if (!completedTaskId || history.length === 0) {
      return;
    }
    const lastIdx = history.length - 1;
    const lastItem = history[lastIdx];
    if (lastItem.role !== "assistant") {
      return;
    }
    const fromPrefix = `live:${completedTaskId}`;
    const toPrefix = this.getHistoryCardKey(lastItem, lastIdx);
    for (const section of ["thinking", "tools", "files"] as const) {
      const liveVal = this.expandedSections.get(`${fromPrefix}:${section}`);
      if (liveVal !== undefined) {
        this.expandedSections.set(`${toPrefix}:${section}`, liveVal);
        this.expandedSections.delete(`${fromPrefix}:${section}`);
      }
    }
    this.renderedHistorySignature = "";
  }

  public render(
    history: ChatHistoryItem[],
    activeTask: ActiveTaskState | null,
    activeModel: string,
    checkpointMap: Record<string, CheckpointUiState> = {},
    activeWorkspace = "",
  ): void {
    const prevScrollTop = this.chatStreamEl.scrollTop;
    const shouldStickBottom = this.autoScrollEnabled;

    // 1. Only rebuild completed history DOM when history or checkpoint state actually changed
    const nextSig = this.computeHistorySignature(history, Boolean(activeTask), checkpointMap, activeWorkspace);
    if (nextSig !== this.renderedHistorySignature) {
      this.renderedHistorySignature = nextSig;
      this.historyContainerEl.innerHTML = "";

      if (history.length === 0 && !activeTask) {
        const emptyBox = document.createElement("div");
        emptyBox.className = "emptyState";
        emptyBox.innerHTML = `
          <div><strong>🤖 T-Gravity Ready (Thinking-First · 0 Cloud Quota)</strong></div>
          <p>All prompts, file edits, AST checks, and commands run locally on your Ollama GPU/CPU with zero cloud tokens spent.</p>
          <p><strong>💡 Tip:</strong> Compact <code>🧠 Thinking</code> models like <code>gemma4:e4b</code> or <code>qwen3.5:4b</code> stay fast on 6–8 GB GPUs and plan edits before touching disk.</p>
        `;
        if (activeWorkspace) {
          const wsNote = document.createElement("p");
          const strong = document.createElement("strong");
          strong.textContent = "📁 Active Project: ";
          const code = document.createElement("code");
          code.textContent = activeWorkspace;
          wsNote.appendChild(strong);
          wsNote.appendChild(code);
          emptyBox.appendChild(wsNote);

          const switchHint = document.createElement("p");
          switchHint.textContent =
            "ℹ️ Opened a different project? Select '🆕 New / Auto-Detect' above or send `!local status` (0 quota) in the main chat to auto-link.";
          emptyBox.appendChild(switchHint);
        } else {
          const waitNote = document.createElement("p");
          const strong = document.createElement("strong");
          strong.textContent = "🧭 Auto-Detect Mode (Safe Lock): ";
          waitNote.appendChild(strong);
          waitNote.appendChild(
            document.createTextNode(
              "Waiting for your new project path. Send `!local status` (0 cloud quota) or any message in the main chat — T-Gravity will link to your project automatically within 1 second.",
            ),
          );
          emptyBox.appendChild(waitNote);
        }
        this.historyContainerEl.appendChild(emptyBox);
      } else {
        for (let idx = 0; idx < history.length; idx += 1) {
          const item = history[idx];
          this.historyContainerEl.appendChild(
            this.createMessageCard(item, this.getHistoryCardKey(item, idx), activeModel, checkpointMap),
          );
        }
      }
    }

    // 2. Update live task card in-place so open <details> boxes, text selection, and inner scroll never reset
    this.renderLiveTaskInPlace(history, activeTask, activeModel);

    if (shouldStickBottom) {
      this.chatStreamEl.scrollTop = this.chatStreamEl.scrollHeight;
    } else {
      this.chatStreamEl.scrollTop = prevScrollTop;
    }
  }

  private getHistoryCardKey(item: ChatHistoryItem, index: number): string {
    return item.id ? `hist:${item.id}` : `hist-idx:${index}:${item.role}`;
  }

  private computeHistorySignature(
    history: ChatHistoryItem[],
    hasActiveTask: boolean,
    checkpointMap: Record<string, CheckpointUiState>,
    activeWorkspace = "",
  ): string {
    if (history.length === 0) {
      return `${hasActiveTask ? "empty-active" : "empty-idle"}|${activeWorkspace}`;
    }
    return history
      .map((item, idx) => {
        const cpId = item.checkpointId ?? "";
        const cp = cpId ? checkpointMap[cpId] : undefined;
        const cpSig = cp ? `${cp.id}:${cp.reverted ? 1 : 0}:${cp.redoCheckpointId ?? ""}` : "";
        return `${this.getHistoryCardKey(item, idx)}|${item.content.length}|${(item.thinking ?? "").length}|${(item.toolLogs ?? []).length}|${(item.changedFiles ?? []).length}|${cpSig}`;
      })
      .join(";");
  }

  private bindDetailsPersistence(details: HTMLDetailsElement, sectionKey: string, defaultOpen: boolean): void {
    const saved = this.expandedSections.get(sectionKey);
    details.open = saved !== undefined ? saved : defaultOpen;
    details.addEventListener("toggle", () => {
      this.expandedSections.set(sectionKey, details.open);
    });
  }

  private renderLiveTaskInPlace(
    history: ChatHistoryItem[],
    activeTask: ActiveTaskState | null,
    activeModel: string,
  ): void {
    if (!activeTask) {
      if (this.liveCardDom || this.liveContainerEl.childElementCount > 0) {
        this.liveContainerEl.innerHTML = "";
        this.liveCardDom = null;
      }
      return;
    }

    const taskId = activeTask.taskId || "active";

    if (!this.liveCardDom || this.liveCardDom.taskId !== taskId) {
      this.liveContainerEl.innerHTML = "";

      const lastHistory = history[history.length - 1];
      if (
        activeTask.source === "mainChat" &&
        activeTask.prompt &&
        (!lastHistory || lastHistory.role !== "user" || lastHistory.content !== activeTask.prompt)
      ) {
        this.liveContainerEl.appendChild(
          this.createMessageCard(
            { role: "user", source: "mainChat", content: activeTask.prompt },
            `live-user:${taskId}`,
            activeModel,
          ),
        );
      }

      const cardPrefix = `live:${taskId}`;
      const card = document.createElement("article");
      card.className = "messageCard assistant";

      const header = document.createElement("div");
      header.className = "messageHeader";
      card.appendChild(header);

      const thinkingDetails = document.createElement("details");
      thinkingDetails.className = "detailsBox hidden";
      const thinkingSummary = document.createElement("summary");
      thinkingSummary.textContent = "🧠 Reasoning Process";
      const thinkingBody = document.createElement("div");
      thinkingBody.className = "thinkingBody";
      thinkingDetails.appendChild(thinkingSummary);
      thinkingDetails.appendChild(thinkingBody);
      this.bindDetailsPersistence(thinkingDetails, `${cardPrefix}:thinking`, false);
      card.appendChild(thinkingDetails);

      const replyBody = document.createElement("div");
      replyBody.className = "messageBody";
      card.appendChild(replyBody);

      const toolsDetails = document.createElement("details");
      toolsDetails.className = "detailsBox hidden";
      const toolsSummary = document.createElement("summary");
      const toolsList = document.createElement("ul");
      toolsList.className = "toolList";
      toolsDetails.appendChild(toolsSummary);
      toolsDetails.appendChild(toolsList);
      this.bindDetailsPersistence(toolsDetails, `${cardPrefix}:tools`, true);
      card.appendChild(toolsDetails);

      const filesDetails = document.createElement("details");
      filesDetails.className = "detailsBox hidden";
      const filesSummary = document.createElement("summary");
      const filesBody = document.createElement("div");
      filesDetails.appendChild(filesSummary);
      filesDetails.appendChild(filesBody);
      this.bindDetailsPersistence(filesDetails, `${cardPrefix}:files`, false);
      card.appendChild(filesDetails);

      this.liveContainerEl.appendChild(card);
      this.liveCardDom = {
        taskId,
        cardEl: card,
        headerEl: header,
        thinkingDetailsEl: thinkingDetails,
        thinkingBodyEl: thinkingBody,
        replyBodyEl: replyBody,
        toolsDetailsEl: toolsDetails,
        toolsSummaryEl: toolsSummary,
        toolsListEl: toolsList,
        filesDetailsEl: filesDetails,
        filesSummaryEl: filesSummary,
        filesBodyEl: filesBody,
        lastThinkingText: "",
        lastReplyText: "",
        lastToolCount: -1,
        lastFileCount: -1,
      };
    }

    const dom = this.liveCardDom;
    const modelLabel = activeTask.model || activeModel;
    const headerText =
      activeTask.source === "mainChat"
        ? `🤖 T-Gravity · Main Chat Live (${modelLabel} · 0 Quota)`
        : `🤖 T-Gravity (${modelLabel} · 0 Quota)`;
    if (dom.headerEl.textContent !== headerText) {
      dom.headerEl.textContent = headerText;
    }

    const nextThinking = activeTask.thinkingText || "";
    dom.thinkingDetailsEl.classList.toggle("hidden", !nextThinking);
    if (nextThinking !== dom.lastThinkingText) {
      const tb = dom.thinkingBodyEl;
      const wasInnerNearBottom = tb.scrollHeight - tb.scrollTop - tb.clientHeight <= 32;
      const prevInnerScrollTop = tb.scrollTop;
      tb.textContent = nextThinking;
      dom.lastThinkingText = nextThinking;
      if (dom.thinkingDetailsEl.open) {
        tb.scrollTop = wasInnerNearBottom ? tb.scrollHeight : prevInnerScrollTop;
      }
    }

    const nextReply = activeTask.replyText || "⏳ Local model is thinking / running tools...";
    if (nextReply !== dom.lastReplyText) {
      dom.replyBodyEl.textContent = nextReply;
      dom.lastReplyText = nextReply;
    }

    const toolLogs = activeTask.toolLogs ?? [];
    dom.toolsDetailsEl.classList.toggle("hidden", toolLogs.length === 0);
    if (toolLogs.length !== dom.lastToolCount) {
      dom.lastToolCount = toolLogs.length;
      dom.toolsSummaryEl.textContent = `🛠️ Local Tool Steps (${toolLogs.length})`;
      dom.toolsListEl.innerHTML = "";
      for (const log of toolLogs) {
        const li = document.createElement("li");
        li.textContent = log.summary ?? log.toolName ?? "Tool";
        dom.toolsListEl.appendChild(li);
      }
    }

    const changedFiles = activeTask.changedFiles ?? [];
    dom.filesDetailsEl.classList.toggle("hidden", changedFiles.length === 0);
    if (changedFiles.length !== dom.lastFileCount) {
      dom.lastFileCount = changedFiles.length;
      dom.filesSummaryEl.textContent = `📝 Modified Files (${changedFiles.length})`;
      dom.filesBodyEl.innerHTML = "";
      for (const change of changedFiles) {
        if (change.diff) {
          const pre = document.createElement("pre");
          pre.className = "diffPre";
          pre.textContent = change.diff;
          dom.filesBodyEl.appendChild(pre);
        }
      }
    }
  }

  private createMessageCard(
    item: ChatHistoryItem,
    cardKey: string,
    activeModel: string,
    checkpointMap: Record<string, CheckpointUiState> = {},
  ): HTMLElement {
    const card = document.createElement("article");
    card.className = `messageCard ${item.role}`;

    const header = document.createElement("div");
    header.className = "messageHeader";
    if (item.role === "user") {
      header.textContent = item.source === "mainChat" ? "💬 You (Main Chat · !local)" : "👤 You";
    } else {
      const modelLabel = item.model ?? activeModel;
      header.textContent =
        item.source === "mainChat"
          ? `🤖 T-Gravity · Main Chat Live (${modelLabel} · 0 Quota)`
          : `🤖 T-Gravity (${modelLabel} · 0 Quota)`;
    }
    card.appendChild(header);

    if (item.thinking) {
      const details = document.createElement("details");
      details.className = "detailsBox";
      const summary = document.createElement("summary");
      summary.textContent = "🧠 Reasoning Process";
      const pre = document.createElement("div");
      pre.className = "thinkingBody";
      pre.textContent = item.thinking;
      details.appendChild(summary);
      details.appendChild(pre);
      this.bindDetailsPersistence(details, `${cardKey}:thinking`, false);
      card.appendChild(details);
    }

    const body = document.createElement("div");
    body.className = "messageBody";
    body.textContent = item.content;
    card.appendChild(body);

    if (item.toolLogs && item.toolLogs.length > 0) {
      const details = document.createElement("details");
      details.className = "detailsBox";
      const summary = document.createElement("summary");
      summary.textContent = `🛠️ Local Tool Steps (${item.toolLogs.length})`;
      const list = document.createElement("ul");
      list.className = "toolList";
      for (const log of item.toolLogs) {
        const li = document.createElement("li");
        li.textContent = log.summary ?? log.toolName ?? "Tool";
        list.appendChild(li);
      }
      details.appendChild(summary);
      details.appendChild(list);
      this.bindDetailsPersistence(details, `${cardKey}:tools`, true);
      card.appendChild(details);
    }

    if (item.changedFiles && item.changedFiles.length > 0) {
      const details = document.createElement("details");
      details.className = "detailsBox";
      const summary = document.createElement("summary");
      summary.textContent = `📝 Modified Files (${item.changedFiles.length})`;
      details.appendChild(summary);
      const validCp = item.role === "assistant" && item.checkpointId ? checkpointMap[item.checkpointId] : undefined;
      for (const change of item.changedFiles) {
        const relPath = (change.path ?? "").trim();
        if (relPath) {
          const fileHeader = document.createElement("div");
          fileHeader.className = "fileDiffHeader";
          const pathLabel = document.createElement("span");
          pathLabel.className = "fileDiffPath";
          pathLabel.textContent = `📄 ${relPath}`;
          fileHeader.appendChild(pathLabel);

          if (validCp && this.onRestoreCheckpointFile) {
            const fileRestoreBtn = document.createElement("button");
            fileRestoreBtn.type = "button";
            fileRestoreBtn.className = "btn checkpointBtn";
            fileRestoreBtn.textContent = "↩️ Restore file";
            fileRestoreBtn.title = `Restore only ${relPath} to its state before checkpoint ${validCp.id}`;
            fileRestoreBtn.addEventListener("click", () => {
              this.onRestoreCheckpointFile?.(validCp.id, relPath);
            });
            fileHeader.appendChild(fileRestoreBtn);
          }
          details.appendChild(fileHeader);
        }
        if (change.diff) {
          const pre = document.createElement("pre");
          pre.className = "diffPre";
          pre.textContent = change.diff;
          details.appendChild(pre);
        }
      }
      this.bindDetailsPersistence(details, `${cardKey}:files`, false);
      card.appendChild(details);
    }

    if (item.role === "assistant" && item.checkpointId) {
      const cp = checkpointMap[item.checkpointId];
      if (cp) {
        const cpBar = document.createElement("div");
        cpBar.className = "checkpointBar";

        const badge = document.createElement("span");
        badge.className = "checkpointBadge";
        if (cp.reverted) {
          badge.textContent = "↩️ Reverted";
        } else {
          const shellNote = cp.hadShellCommands ? " · ⚠️ ran shell cmd" : "";
          badge.textContent = `📌 Checkpoint (${cp.fileCount ?? 0} file${(cp.fileCount ?? 0) === 1 ? "" : "s"}${shellNote})`;
        }
        cpBar.appendChild(badge);

        if (!cp.reverted && this.onRestoreCheckpoint) {
          const revertBtn = document.createElement("button");
          revertBtn.type = "button";
          revertBtn.className = "btn checkpointBtn";
          revertBtn.textContent = "↩️ Revert";
          revertBtn.title = `Revert file changes from checkpoint ${cp.id} (creates automatic Redo backup)`;
          revertBtn.addEventListener("click", () => {
            this.onRestoreCheckpoint?.(cp.id, false);
          });
          cpBar.appendChild(revertBtn);
        } else if (cp.reverted && cp.redoCheckpointId && this.onRestoreCheckpoint) {
          const redoId = cp.redoCheckpointId;
          const redoBtn = document.createElement("button");
          redoBtn.type = "button";
          redoBtn.className = "btn checkpointBtn";
          redoBtn.textContent = "↪️ Redo";
          redoBtn.title = `Reapply file changes from safety backup ${redoId}`;
          redoBtn.addEventListener("click", () => {
            this.onRestoreCheckpoint?.(redoId, true);
          });
          cpBar.appendChild(redoBtn);
        }

        card.appendChild(cpBar);
      }
    }

    return card;
  }
}
