// T-Gravity MCP App UI entry point (composes McpBridge, StreamRenderer, and SettingsDrawerController)
import { McpBridge } from "./mcpBridge";
import { SettingsDrawerController } from "./settingsDrawer";
import {
  HOOK_WATCH_INTERVAL_MS,
  POLL_INTERVAL_MS,
  createDefaultConfig,
  createDefaultHealth,
  formatCompactTokens,
  formatError,
  formatModelOptionLabel,
  isSmallModelForMicroStep,
  type ActiveTaskState,
  type ChatHistoryItem,
  type CheckpointTimelineItem,
  type CheckpointUiState,
  type HealthSnapshot,
  type LocalAiConfig,
  type OllamaModelInfo,
  type RunningModelInfo,
  type StateSnapshot,
  type TelemetryMetrics,
} from "./state";
import { StreamRenderer } from "./streamRenderer";

class TGravityPanelApp {
  private readonly bridge = new McpBridge();
  private config: LocalAiConfig = createDefaultConfig();
  private health: HealthSnapshot = createDefaultHealth();
  private history: ChatHistoryItem[] = [];
  private activeWorkspace = "";
  private recentWorkspaces: string[] = [];
  private userPinnedWorkspace = false;
  private isWaitingForNewWorkspace = false;
  private lastWorkspaceUpdatedAt = 0;
  private waitingWorkspaceSinceTs = 0;
  private activeTask: ActiveTaskState | null = null;
  private checkpointMap: Record<string, CheckpointUiState> = {};
  private checkpointTimeline: CheckpointTimelineItem[] = [];
  private isCheckpointDrawerOpen = false;
  private isRestoringCheckpoint = false;
  private pollTimerId: number | null = null;
  private hookWatchTimerId: number | null = null;
  private isStartingTask = false;
  private lastCompletedReply = "";
  private lastMetrics: TelemetryMetrics = {};
  private consecutivePollErrors = 0;
  private pollSessionNonce = 0;

  private streamRenderer!: StreamRenderer;
  private settingsDrawer!: SettingsDrawerController;

  // Top-level DOM controls
  private statusBadgeEl!: HTMLElement;
  private localModeBtnEl!: HTMLButtonElement;
  private checkpointsToggleBtnEl!: HTMLButtonElement;
  private checkpointDrawerEl!: HTMLElement;
  private checkpointListEl!: HTMLElement;
  private rewindChatCheckboxEl!: HTMLInputElement;
  private closeCheckpointDrawerBtnEl!: HTMLButtonElement;
  private settingsToggleBtnEl!: HTMLButtonElement;
  private modelSelectEl!: HTMLSelectElement;
  private workspaceSelectEl!: HTMLSelectElement;
  private refreshBtnEl!: HTMLButtonElement;
  private permissionSelectEl!: HTMLSelectElement;
  private thinkingBtnEl!: HTMLButtonElement;
  private microStepBtnEl!: HTMLButtonElement;
  private toastBannerEl!: HTMLElement;
  private approvalCardEl!: HTMLElement;
  private approvalCommandEl!: HTMLElement;
  private approveBtnEl!: HTMLButtonElement;
  private rejectBtnEl!: HTMLButtonElement;
  private promptTextareaEl!: HTMLTextAreaElement;
  private sendBtnEl!: HTMLButtonElement;
  private stopBtnEl!: HTMLButtonElement;
  private clearBtnEl!: HTMLButtonElement;
  private attachContextBtnEl!: HTMLButtonElement;
  private sendMainChatBtnEl!: HTMLButtonElement;
  private speedStatEl!: HTMLElement;
  private ctxStatEl!: HTMLElement;
  private ctxBarFillEl!: HTMLElement;
  private vramPillEl!: HTMLElement;

  public async initialize(): Promise<void> {
    this.renderShell();
    this.bindDomEvents();
    this.bindKeyboardShortcuts();

    try {
      const caps = await this.bridge.connect((snapshot) => this.applySnapshot(snapshot));
      this.attachContextBtnEl.classList.toggle("hidden", !caps.canAttachContext);
      this.sendMainChatBtnEl.classList.toggle("hidden", !caps.canSendMessage);
      await this.refreshState();
      this.startHookWatcher();
    } catch (err) {
      this.showToast(`❌ Failed to connect to Antigravity host: ${formatError(err)}`, true);
    }
  }

  private renderShell(): void {
    const root = document.getElementById("root");
    if (!root) {
      return;
    }

    root.innerHTML = `
      <div class="appShell">
        <header class="topBar">
          <div class="brandGroup">
            <span class="brandTitle">🤖 T-Gravity (Ollama · 0 Quota)</span>
            <span id="statusBadge" class="statusBadge offline">🔴 Checking...</span>
          </div>
          <div class="topActions">
            <button id="localModeBtn" class="btn" type="button" title="Toggle persistent Local Mode for the main Antigravity chat">
              ⚪ Local Mode: OFF
            </button>
            <button id="checkpointsToggleBtn" class="btn" type="button" title="Open Checkpoint Timeline (Revert, Redo, Chain Rewind)">📌 History</button>
            <button id="settingsToggleBtn" class="btn" type="button">⚙️ Settings</button>
          </div>
        </header>

        <section class="controlStrip">
          <div class="controlField">
            <select id="workspaceSelect" class="selectInput workspaceSelect" title="Active project workspace (isolated chat history &amp; checkpoints)"></select>
          </div>
          <div class="controlField">
            <select id="modelSelect" class="selectInput" title="Active Ollama model"></select>
            <button id="refreshBtn" class="btn" type="button" title="Refresh installed models, active workspace, and status">🔄 Refresh</button>
          </div>
          <div class="controlField">
            <select id="permissionSelect" class="selectInput" title="Local agent permission profile">
              <option value="chatOnly">💬 Chat Only</option>
              <option value="safeEdit">✏️ Safe Edit</option>
              <option value="fullAgent">⚡ Full Agent</option>
            </select>
          </div>
          <button id="thinkingBtn" class="btn btnActive" type="button" title="Toggle model reasoning (thinking) steps">🧠 Thinking: Concise</button>
          <button id="microStepBtn" class="btn btnActive" type="button" title="Micro-Step Thinking Loop (Auto for ≤ 9B models; click to cycle Auto / On / Off)">🧩 Micro: Auto</button>
        </section>

        <section id="settingsDrawer" class="settingsDrawer hidden">
          <div class="settingsGrid2">
            <div class="settingsRow">
              <label class="settingsLabel" for="ollamaUrlInput">🌐 Ollama Server URL</label>
              <input id="ollamaUrlInput" class="textInput" type="text" placeholder="http://localhost:11434" />
            </div>
            <div class="settingsRow">
              <label class="settingsLabel" for="workspaceInput">📁 Default Workspace Path</label>
              <input id="workspaceInput" class="textInput" type="text" placeholder="Leave empty for current directory" />
            </div>
          </div>

          <div class="settingsGrid2">
            <div class="settingsRow">
              <label class="settingsLabel" for="contextLengthSelect">📏 Context Window (num_ctx)</label>
              <select id="contextLengthSelect" class="selectInput">
                <option value="8192">8192 (Low VRAM)</option>
                <option value="16384">16384 (Recommended · 6 GB VRAM)</option>
                <option value="32768">32768 (Large Codebase)</option>
              </select>
            </div>
            <div class="settingsRow">
              <label class="settingsLabel" for="temperatureInput">🎯 Temperature (0.0 - 1.0 · 0.2 for coding)</label>
              <input id="temperatureInput" class="textInput" type="number" min="0" max="2" step="0.05" value="0.2" />
            </div>
          </div>

          <div class="settingsGrid2">
            <div class="settingsRow">
              <label class="settingsLabel" for="maxThinkingCharsInput">🧠 Thinking Cap (chars · Think → Act)</label>
              <input id="maxThinkingCharsInput" class="textInput" type="number" min="400" max="20000" step="200" value="1200" />
            </div>
            <div class="settingsRow">
              <label class="settingsLabel" for="maxThinkingSecondsInput">⏱️ Thinking Time Cap (seconds)</label>
              <input id="maxThinkingSecondsInput" class="textInput" type="number" min="10" max="300" step="5" value="40" />
            </div>
          </div>

          <div class="settingsRow">
            <label class="settingsLabel" for="thinkingStyleSelect">✍️ Thinking Style (Chain-of-Draft)</label>
            <select id="thinkingStyleSelect" class="selectInput">
              <option value="concise">Concise / Chain-of-Draft (Short notes · Faster & Focused · Recommended)</option>
              <option value="detailed">Detailed (Full step-by-step deep reasoning)</option>
            </select>
          </div>

          <div class="settingsGrid2">
            <div class="settingsRow">
              <label class="settingsLabel" for="microStepModeSelect">🧩 Micro-Step Thinking Loop</label>
              <select id="microStepModeSelect" class="selectInput">
                <option value="auto">Auto (Small models ≤ 9B · Recommended)</option>
                <option value="on">On (Enable for all models, incl. 14B+)</option>
                <option value="off">Off (Disable for all models)</option>
              </select>
            </div>
            <div class="settingsRow">
              <label class="settingsLabel" for="routingSelect">🔀 Main Chat Routing Mode</label>
              <select id="routingSelect" class="selectInput">
                <option value="manual">Manual (!local prefix or Local Mode toggle)</option>
                <option value="alwaysLocal">Always Local (Route all messages to Ollama)</option>
                <option value="smartAuto">Smart Auto (Extension hook)</option>
              </select>
            </div>
          </div>

          <div class="settingsRow">
            <label class="settingsLabel" for="pullModelInput">📥 Pull New Ollama Model (Thinking-First Presets)</label>
            <div class="pullRow">
              <input id="pullModelInput" class="textInput" type="text" placeholder="e.g. gemma4:e4b or qwen3.5:4b" />
              <button id="pullModelBtn" class="btn btnSuccess" type="button">📥 Pull Model</button>
            </div>
            <div class="presetChips">
              <button class="chipBtn" type="button" data-preset="gemma4:e4b">🧠 gemma4:e4b (Recommended · 6 GB GPU)</button>
              <button class="chipBtn" type="button" data-preset="qwen3.5:4b">🧠 qwen3.5:4b (Compact · 4-6 GB GPU)</button>
              <button class="chipBtn" type="button" data-preset="qwen3:8b">🧠 qwen3:8b (Deep Reasoning · 8 GB)</button>
              <button class="chipBtn" type="button" data-preset="qwen2.5-coder:7b">⚡ qwen2.5-coder:7b (Coder · 6-8 GB)</button>
            </div>
          </div>

          <div class="settingsActions">
            <button id="closeSettingsBtn" class="btn" type="button">✖ Close <kbd>Esc</kbd></button>
            <button id="saveSettingsBtn" class="btn btnPrimary" type="button">💾 Save Settings</button>
          </div>
        </section>

        <section id="checkpointDrawer" class="settingsDrawer hidden">
          <div class="checkpointDrawerHeader">
            <strong>📌 Checkpoint Timeline</strong>
            <label class="checkpointCheckLabel" title="When rewinding to an earlier checkpoint, also trim chat messages from that turn onward">
              <input id="rewindChatCheckbox" type="checkbox" />
              <span>Also rewind chat</span>
            </label>
            <button id="closeCheckpointDrawerBtn" class="btn" type="button">✖ Close</button>
          </div>
          <div id="checkpointList" class="checkpointList"></div>
        </section>

        <div id="toastBanner" class="toastBanner hidden"></div>

        <main id="chatStream" class="chatStream">
          <div id="historyContainer" class="chatStreamSection"></div>
          <div id="liveContainer" class="chatStreamSection"></div>
        </main>

        <section id="approvalCard" class="approvalCard hidden">
          <div><strong>⚠️ Command Approval Required</strong></div>
          <pre id="approvalCommand" class="approvalCommand"></pre>
          <div class="approvalActions">
            <button id="approveBtn" class="btn btnSuccess" type="button">✅ Approve</button>
            <button id="rejectBtn" class="btn btnDanger" type="button">❌ Reject</button>
          </div>
        </section>

        <section id="telemetryBar" class="telemetryBar" aria-label="Local model telemetry">
          <div class="telemetryGroup">
            <span id="speedStat" class="telemetryItem" title="Latest local generation speed (tokens/sec)">⚡ — tok/s</span>
            <span class="telemetryItem" title="Context window usage (prompt + generated tokens vs num_ctx)">
              <span id="ctxStat">📏 Ctx — / 16K</span>
              <span class="ctxBarTrack"><span id="ctxBarFill" class="ctxBarFill"></span></span>
            </span>
          </div>
          <span id="vramPill" class="vramPill" title="Live Ollama /api/ps GPU VRAM vs CPU RAM residency">⚪ VRAM idle</span>
        </section>

        <footer class="composer">
          <textarea
            id="promptTextarea"
            class="promptTextarea"
            placeholder="Ask T-Gravity... (Enter: Send · Shift+Enter: New line)"
          ></textarea>
          <div class="composerFooter">
            <div class="composerLeft">
              <button id="sendBtn" class="btn btnPrimary" type="button">📤 Send <kbd>Enter</kbd></button>
              <button id="stopBtn" class="btn btnDanger hidden" type="button">⏹ Stop <kbd>Esc</kbd></button>
              <button id="clearBtn" class="btn" type="button">🗑️ Clear</button>
              <span class="shortcutHint"><kbd>Ctrl+L</kbd> Focus</span>
            </div>
            <div class="composerRight">
              <button id="attachContextBtn" class="btn hidden" type="button">📎 Attach to Main Chat</button>
              <button id="sendMainChatBtn" class="btn hidden" type="button">💬 Send to Main Chat</button>
            </div>
          </div>
        </footer>
      </div>
    `;

    const mustGet = (id: string): HTMLElement => this.mustGetEl(id);
    this.statusBadgeEl = mustGet("statusBadge");
    this.localModeBtnEl = mustGet("localModeBtn") as HTMLButtonElement;
    this.checkpointsToggleBtnEl = mustGet("checkpointsToggleBtn") as HTMLButtonElement;
    this.checkpointDrawerEl = mustGet("checkpointDrawer");
    this.checkpointListEl = mustGet("checkpointList");
    this.rewindChatCheckboxEl = mustGet("rewindChatCheckbox") as HTMLInputElement;
    this.closeCheckpointDrawerBtnEl = mustGet("closeCheckpointDrawerBtn") as HTMLButtonElement;
    this.settingsToggleBtnEl = mustGet("settingsToggleBtn") as HTMLButtonElement;
    this.modelSelectEl = mustGet("modelSelect") as HTMLSelectElement;
    this.workspaceSelectEl = mustGet("workspaceSelect") as HTMLSelectElement;
    this.refreshBtnEl = mustGet("refreshBtn") as HTMLButtonElement;
    this.permissionSelectEl = mustGet("permissionSelect") as HTMLSelectElement;
    this.thinkingBtnEl = mustGet("thinkingBtn") as HTMLButtonElement;
    this.microStepBtnEl = mustGet("microStepBtn") as HTMLButtonElement;
    this.toastBannerEl = mustGet("toastBanner");
    this.approvalCardEl = mustGet("approvalCard");
    this.approvalCommandEl = mustGet("approvalCommand");
    this.approveBtnEl = mustGet("approveBtn") as HTMLButtonElement;
    this.rejectBtnEl = mustGet("rejectBtn") as HTMLButtonElement;
    this.promptTextareaEl = mustGet("promptTextarea") as HTMLTextAreaElement;
    this.sendBtnEl = mustGet("sendBtn") as HTMLButtonElement;
    this.stopBtnEl = mustGet("stopBtn") as HTMLButtonElement;
    this.clearBtnEl = mustGet("clearBtn") as HTMLButtonElement;
    this.attachContextBtnEl = mustGet("attachContextBtn") as HTMLButtonElement;
    this.sendMainChatBtnEl = mustGet("sendMainChatBtn") as HTMLButtonElement;
    this.speedStatEl = mustGet("speedStat");
    this.ctxStatEl = mustGet("ctxStat");
    this.ctxBarFillEl = mustGet("ctxBarFill");
    this.vramPillEl = mustGet("vramPill");

    this.streamRenderer = new StreamRenderer(
      mustGet("chatStream"),
      mustGet("historyContainer"),
      mustGet("liveContainer"),
      (checkpointId, isRedo) => {
        void this.restoreCheckpoint(checkpointId, isRedo);
      },
      (checkpointId, relPath) => {
        void this.restoreCheckpointFile(checkpointId, relPath);
      },
    );

    this.settingsDrawer = new SettingsDrawerController(mustGet, {
      getConfig: () => this.config,
      onSaveConfig: (updates) => this.saveConfigUpdates(updates),
      onPullModel: (modelName) => this.pullModel(modelName),
      onToast: (msg, isErr) => this.showToast(msg, isErr),
    });
  }

  private mustGetEl(id: string): HTMLElement {
    const found = document.getElementById(id);
    if (!found) {
      throw new Error(`UI element not found: #${id}`);
    }
    return found;
  }

  private bindDomEvents(): void {
    this.refreshBtnEl.addEventListener("click", () => {
      void this.refreshState();
    });

    this.localModeBtnEl.addEventListener("click", () => {
      void this.saveConfigUpdates({ isLocalModeEnabled: !this.config.isLocalModeEnabled });
    });

    this.workspaceSelectEl.addEventListener("change", () => {
      const selectedWs = this.workspaceSelectEl.value;
      if (selectedWs === "__auto__") {
        this.enterAutoDetectWorkspaceMode();
      } else if (selectedWs && selectedWs !== this.activeWorkspace) {
        void this.switchWorkspace(selectedWs);
      }
    });

    this.modelSelectEl.addEventListener("change", () => {
      const selectedModel = this.modelSelectEl.value;
      if (selectedModel) {
        void this.saveConfigUpdates({ activeModel: selectedModel });
      }
    });

    this.permissionSelectEl.addEventListener("change", () => {
      const mode = this.permissionSelectEl.value as LocalAiConfig["permissionMode"];
      void this.saveConfigUpdates({ permissionMode: mode });
    });

    this.thinkingBtnEl.addEventListener("click", () => {
      void this.saveConfigUpdates({ enableThinking: !this.config.enableThinking });
    });

    this.microStepBtnEl.addEventListener("click", () => {
      const current = this.config.microStepMode ?? "auto";
      const nextMode: "auto" | "on" | "off" = current === "auto" ? "on" : current === "on" ? "off" : "auto";
      void this.saveConfigUpdates({ microStepMode: nextMode });
    });

    this.settingsToggleBtnEl.addEventListener("click", () => {
      if (this.isCheckpointDrawerOpen) {
        this.toggleCheckpointDrawer(false);
      }
      this.settingsDrawer.toggle(!this.settingsDrawer.isOpen);
    });

    this.checkpointsToggleBtnEl.addEventListener("click", () => {
      if (this.settingsDrawer.isOpen) {
        this.settingsDrawer.toggle(false);
      }
      this.toggleCheckpointDrawer(!this.isCheckpointDrawerOpen);
    });

    this.closeCheckpointDrawerBtnEl.addEventListener("click", () => {
      this.toggleCheckpointDrawer(false);
    });

    this.sendBtnEl.addEventListener("click", () => {
      void this.sendCurrentPrompt();
    });

    this.stopBtnEl.addEventListener("click", () => {
      void this.cancelActiveTask();
    });

    this.clearBtnEl.addEventListener("click", () => {
      void this.clearHistory();
    });

    this.approveBtnEl.addEventListener("click", () => {
      void this.resolvePendingApproval(true);
    });

    this.rejectBtnEl.addEventListener("click", () => {
      void this.resolvePendingApproval(false);
    });

    this.attachContextBtnEl.addEventListener("click", () => {
      void this.attachLatestToMainChat();
    });

    this.sendMainChatBtnEl.addEventListener("click", () => {
      void this.sendLatestToMainChat();
    });
  }

  private bindKeyboardShortcuts(): void {
    this.promptTextareaEl.addEventListener("keydown", (event: KeyboardEvent) => {
      if (event.key === "Enter" && (!event.shiftKey || event.ctrlKey || event.metaKey)) {
        event.preventDefault();
        void this.sendCurrentPrompt();
      }
    });

    document.addEventListener("keydown", (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        if (this.isCheckpointDrawerOpen) {
          event.preventDefault();
          this.toggleCheckpointDrawer(false);
          return;
        }
        if (this.settingsDrawer.isOpen) {
          event.preventDefault();
          this.settingsDrawer.toggle(false);
          return;
        }
        if (this.activeTask && (this.activeTask.status === "running" || this.activeTask.status === "awaitingApproval")) {
          event.preventDefault();
          void this.cancelActiveTask();
          return;
        }
      }

      if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "l") {
        event.preventDefault();
        this.promptTextareaEl.focus();
      }
    });
  }

  private async refreshState(): Promise<void> {
    this.userPinnedWorkspace = false;
    this.isWaitingForNewWorkspace = false;
    try {
      const data = (await this.bridge.callServer("appGetState", {})) as unknown as StateSnapshot;
      const prevWs = this.activeWorkspace;
      this.applySnapshot(data);
      if (prevWs && this.activeWorkspace && prevWs !== this.activeWorkspace) {
        this.streamRenderer.resetAll();
        this.renderConversation();
        if (this.isCheckpointDrawerOpen) {
          void this.loadCheckpointTimeline();
        }
      }
    } catch (err) {
      this.showToast(`❌ Failed to refresh state: ${formatError(err)}`, true);
    }
  }

  private async switchWorkspace(targetWorkspace: string): Promise<void> {
    if (this.activeTask && (this.activeTask.status === "running" || this.activeTask.status === "awaitingApproval")) {
      this.showToast("⚠️ Wait for the active task to finish before switching projects.", true);
      this.renderControls();
      return;
    }
    try {
      const data = (await this.bridge.callServer("appSwitchWorkspace", {
        workspacePath: targetWorkspace,
      })) as unknown as StateSnapshot;
      this.isWaitingForNewWorkspace = false;
      this.userPinnedWorkspace = true;
      this.streamRenderer.resetAll();
      this.applySnapshot(data);
      if (this.isCheckpointDrawerOpen) {
        void this.loadCheckpointTimeline();
      }
      const folderName = targetWorkspace.replace(/\\/g, "/").split("/").filter(Boolean).pop() || targetWorkspace;
      this.showToast(`📁 Switched to project: ${folderName}`, false);
    } catch (err) {
      this.showToast(formatError(err), true);
      this.renderControls();
    }
  }

  private enterAutoDetectWorkspaceMode(): void {
    if (this.activeTask && (this.activeTask.status === "running" || this.activeTask.status === "awaitingApproval")) {
      this.showToast("⚠️ Wait for the active task to finish first.", true);
      this.renderControls();
      return;
    }
    this.isWaitingForNewWorkspace = true;
    this.userPinnedWorkspace = false;
    this.waitingWorkspaceSinceTs = this.lastWorkspaceUpdatedAt;
    this.activeWorkspace = "";
    this.history = [];
    this.checkpointMap = {};
    this.streamRenderer.resetAll();
    this.renderControls();
    this.renderConversation();
    this.showToast("🧭 Auto-detect active: send `!local status` or any message in main chat to link your new project.", false);
  }

  private async saveConfigUpdates(updates: Partial<LocalAiConfig>): Promise<void> {
    try {
      const data = await this.bridge.callServer("appUpdateConfig", { updates });
      this.applySnapshot({
        config: data.config as LocalAiConfig,
        health: data.health as HealthSnapshot,
      });
      this.showToast("💾 Settings updated.", false);
    } catch (err) {
      this.showToast(formatError(err), true);
    }
  }

  private async pullModel(targetModel: string): Promise<void> {
    this.showToast(`📦 Pulling '${targetModel}' via Ollama (this may take a few minutes)...`, false);
    try {
      const data = await this.bridge.callServer("appPullModel", { modelName: targetModel });
      this.applySnapshot({
        config: data.config as LocalAiConfig,
        health: data.health as HealthSnapshot,
      });
      this.showToast(String(data.message ?? `✨ '${targetModel}' pulled and activated.`), false);
    } catch (err) {
      this.showToast(formatError(err), true);
    }
  }

  private async sendCurrentPrompt(): Promise<void> {
    if (this.isStartingTask) {
      return;
    }
    if (this.activeTask && (this.activeTask.status === "running" || this.activeTask.status === "awaitingApproval")) {
      this.showToast("⚠️ Wait for the active local task to finish before sending another prompt.", true);
      return;
    }

    if (this.isWaitingForNewWorkspace) {
      this.showToast(
        "🧭 Waiting for new project path — send `!local status` (0 quota) or any message in the main chat first to auto-link.",
        true,
      );
      return;
    }

    const prompt = this.promptTextareaEl.value.trim();
    if (!prompt) {
      return;
    }

    this.isStartingTask = true;
    this.stopPollingTimer();
    this.promptTextareaEl.value = "";
    this.streamRenderer.enableAutoScroll();
    this.setRunningUi(true);

    try {
      const data = await this.bridge.callServer("appStartChatTask", {
        prompt,
        workspacePath: this.activeWorkspace,
      });
      if (Array.isArray(data.history)) {
        this.history = data.history as ChatHistoryItem[];
      }
      if (data.task) {
        this.activeTask = data.task as ActiveTaskState;
      }
      this.renderConversation();
      this.startPollingTask(String(data.taskId ?? ""));
    } catch (err) {
      this.setRunningUi(false);
      this.showToast(formatError(err), true);
    } finally {
      this.isStartingTask = false;
    }
  }

  private startHookWatcher(): void {
    if (this.hookWatchTimerId !== null) {
      window.clearInterval(this.hookWatchTimerId);
    }
    this.hookWatchTimerId = window.setInterval(() => {
      if (!this.activeTask && !this.settingsDrawer.isPullingModel && !this.isStartingTask) {
        void this.checkLiveHookTask();
      }
    }, HOOK_WATCH_INTERVAL_MS);
  }

  private async checkLiveHookTask(): Promise<void> {
    if (this.activeTask || this.settingsDrawer.isPullingModel || this.isStartingTask) {
      return;
    }
    const startNonce = this.pollSessionNonce;
    try {
      const data = await this.bridge.callServer("appGetLiveHookTask", {
        workspacePath: this.activeWorkspace,
      });
      if (startNonce !== this.pollSessionNonce || this.activeTask || this.isStartingTask) {
        return;
      }
      const detectedWs = typeof data.detectedWorkspace === "string" ? data.detectedWorkspace.trim() : "";
      const wsUpdatedAt = typeof data.workspaceUpdatedAt === "number" ? data.workspaceUpdatedAt : 0;
      if (this.isWaitingForNewWorkspace) {
        if (detectedWs && wsUpdatedAt > this.waitingWorkspaceSinceTs) {
          this.isWaitingForNewWorkspace = false;
          await this.refreshState();
          const linkedName = detectedWs.replace(/\\/g, "/").split("/").filter(Boolean).pop() || detectedWs;
          this.showToast(`📁 Auto-linked to project: ${linkedName}`, false);
        }
        return;
      }
      if (
        detectedWs &&
        !this.userPinnedWorkspace &&
        detectedWs.replace(/\\/g, "/").toLowerCase() !== this.activeWorkspace.replace(/\\/g, "/").toLowerCase()
      ) {
        await this.refreshState();
        return;
      }
      const extTask = data.task as ActiveTaskState | null | undefined;
      if (extTask && extTask.status === "running") {
        this.activeTask = extTask;
        this.setRunningUi(true);
        this.renderConversation();
        this.startPollingTask(extTask.taskId);
      }
    } catch {
      // Silently ignore transient watch errors while idle
    }
  }

  private startPollingTask(taskId: string): void {
    this.stopPollingTimer();
    this.consecutivePollErrors = 0;
    if (!taskId) {
      this.setRunningUi(false);
      return;
    }

    const sessionNonce = this.pollSessionNonce;
    this.pollTimerId = window.setInterval(() => {
      void this.pollTaskOnce(taskId, sessionNonce);
    }, POLL_INTERVAL_MS);
  }

  private stopPollingTimer(): void {
    this.pollSessionNonce += 1;
    if (this.pollTimerId !== null) {
      window.clearInterval(this.pollTimerId);
      this.pollTimerId = null;
    }
  }

  private async pollTaskOnce(taskId: string, expectedNonce: number): Promise<void> {
    if (expectedNonce !== this.pollSessionNonce) {
      return;
    }
    try {
      const data = await this.bridge.callServer("appPollChatTask", { taskId });
      if (expectedNonce !== this.pollSessionNonce) {
        return;
      }
      const task = data.task as ActiveTaskState | undefined;
      if (!task) {
        this.consecutivePollErrors += 1;
        if (this.consecutivePollErrors >= 4) {
          this.stopPollingTimer();
          this.activeTask = null;
          this.setRunningUi(false);
          this.renderApprovalBox();
          this.renderConversation();
        }
        return;
      }
      this.consecutivePollErrors = 0;
      if (Array.isArray(data.runningModels)) {
        this.health.runningModels = data.runningModels as RunningModelInfo[];
      }

      if (task.taskId && task.taskId !== taskId && task.status === "running") {
        this.activeTask = task;
        this.renderApprovalBox();
        this.renderConversation();
        this.startPollingTask(task.taskId);
        return;
      }

      this.activeTask = task;
      if (task.metrics && Object.keys(task.metrics).length > 0) {
        this.lastMetrics = task.metrics;
      }
      this.renderApprovalBox();
      this.renderTelemetryBar();

      if (task.status === "completed" || task.status === "cancelled" || task.status === "error") {
        this.stopPollingTimer();
        this.setRunningUi(false);

        if (task.status === "completed" && task.replyText) {
          this.lastCompletedReply = task.replyText;
        }
        if (task.status === "error" && task.error) {
          this.showToast(task.error, true);
        }

        const completedTaskId = task.taskId;
        const postNonce = this.pollSessionNonce;
        await this.refreshState();
        if (postNonce !== this.pollSessionNonce) {
          return;
        }
        this.streamRenderer.transferLiveExpandedState(completedTaskId, this.history);
        this.activeTask = null;
        this.renderApprovalBox();
        this.renderConversation();
        return;
      }

      this.renderConversation();
    } catch (err) {
      if (expectedNonce !== this.pollSessionNonce) {
        return;
      }
      this.consecutivePollErrors += 1;
      if (this.consecutivePollErrors < 8) {
        return;
      }
      this.stopPollingTimer();
      this.activeTask = null;
      this.setRunningUi(false);
      this.renderApprovalBox();
      this.renderConversation();
      this.showToast(`❌ Failed to poll task status: ${formatError(err)}`, true);
    }
  }

  private async resolvePendingApproval(isApproved: boolean): Promise<void> {
    if (!this.activeTask) {
      return;
    }
    try {
      await this.bridge.callServer("appResolveApproval", {
        taskId: this.activeTask.taskId,
        isApproved,
      });
      this.approvalCardEl.classList.add("hidden");
    } catch (err) {
      this.showToast(formatError(err), true);
    }
  }

  private async cancelActiveTask(): Promise<void> {
    const taskId = this.activeTask?.taskId;
    this.stopPollingTimer();
    this.activeTask = null;
    this.setRunningUi(false);
    this.renderApprovalBox();
    this.renderConversation();

    if (!taskId) {
      return;
    }
    try {
      await this.bridge.callServer("appCancelChatTask", { taskId });
      this.showToast("⏹ Stopped.", false);
    } catch (err) {
      this.showToast(formatError(err), true);
    }
  }

  private async clearHistory(): Promise<void> {
    this.stopPollingTimer();
    this.activeTask = null;
    this.setRunningUi(false);
    this.renderApprovalBox();
    this.history = [];
    this.lastCompletedReply = "";
    this.streamRenderer.resetAll();
    this.renderConversation();

    try {
      const data = await this.bridge.callServer("appClearHistory", {
        workspacePath: this.activeWorkspace,
      });
      this.history = (data.history as ChatHistoryItem[]) ?? [];
      this.streamRenderer.invalidateHistory();
      this.renderConversation();
      this.showToast("🗑️ Local chat history cleared.", false);
    } catch (err) {
      this.showToast(formatError(err), true);
    }
  }

  private getLatestAssistantText(): string {
    if (this.activeTask?.replyText) {
      return this.activeTask.replyText;
    }
    for (let idx = this.history.length - 1; idx >= 0; idx -= 1) {
      if (this.history[idx].role === "assistant" && this.history[idx].content) {
        return this.history[idx].content;
      }
    }
    return this.lastCompletedReply;
  }

  private async restoreCheckpoint(checkpointId: string, isRedo: boolean): Promise<void> {
    if (this.isRestoringCheckpoint) {
      return;
    }
    if (this.activeTask && (this.activeTask.status === "running" || this.activeTask.status === "awaitingApproval")) {
      this.showToast("⚠️ Wait for the active task to finish before restoring a checkpoint.", true);
      return;
    }
    this.isRestoringCheckpoint = true;
    try {
      const data = await this.bridge.callServer("appRestoreCheckpoint", {
        checkpointId,
        workspacePath: this.activeWorkspace,
      });
      if (data.checkpointMap && typeof data.checkpointMap === "object") {
        this.checkpointMap = data.checkpointMap as Record<string, CheckpointUiState>;
      }
      this.streamRenderer.invalidateHistory();
      this.renderConversation();
      if (this.isCheckpointDrawerOpen) {
        void this.loadCheckpointTimeline();
      }
      const firstLine = String(data.summary ?? (isRedo ? "↪️ Redo completed." : "↩️ Checkpoint reverted.")).split("\n")[0];
      const hasWarnings =
        (Array.isArray(data.conflictWarnings) && data.conflictWarnings.length > 0) || Boolean(data.hadShellCommands);
      this.showToast(hasWarnings ? `${firstLine} (Check backups/shell note)` : firstLine, false);
    } catch (err) {
      this.showToast(formatError(err), true);
    } finally {
      this.isRestoringCheckpoint = false;
    }
  }

  private async restoreCheckpointFile(checkpointId: string, relPath: string): Promise<void> {
    if (this.isRestoringCheckpoint) {
      return;
    }
    if (this.activeTask && (this.activeTask.status === "running" || this.activeTask.status === "awaitingApproval")) {
      this.showToast("⚠️ Wait for the active task to finish before restoring a file.", true);
      return;
    }
    this.isRestoringCheckpoint = true;
    try {
      const data = await this.bridge.callServer("appRestoreCheckpointFile", {
        checkpointId,
        relPath,
        workspacePath: this.activeWorkspace,
      });
      if (data.checkpointMap && typeof data.checkpointMap === "object") {
        this.checkpointMap = data.checkpointMap as Record<string, CheckpointUiState>;
      }
      if (this.isCheckpointDrawerOpen) {
        void this.loadCheckpointTimeline();
      }
      const firstLine = String(data.summary ?? `↩️ Restored ${relPath}.`).split("\n")[0];
      this.showToast(firstLine, false);
    } catch (err) {
      this.showToast(formatError(err), true);
    } finally {
      this.isRestoringCheckpoint = false;
    }
  }

  private async rewindToCheckpoint(checkpointId: string): Promise<void> {
    if (this.isRestoringCheckpoint) {
      return;
    }
    if (this.activeTask && (this.activeTask.status === "running" || this.activeTask.status === "awaitingApproval")) {
      this.showToast("⚠️ Wait for the active task to finish before rewinding.", true);
      return;
    }
    this.isRestoringCheckpoint = true;
    const truncateHistory = Boolean(this.rewindChatCheckboxEl?.checked);
    try {
      const data = await this.bridge.callServer("appRewindToCheckpoint", {
        checkpointId,
        workspacePath: this.activeWorkspace,
        truncateHistory,
      });
      if (data.checkpointMap && typeof data.checkpointMap === "object") {
        this.checkpointMap = data.checkpointMap as Record<string, CheckpointUiState>;
      }
      if (Array.isArray(data.checkpoints)) {
        this.checkpointTimeline = data.checkpoints as CheckpointTimelineItem[];
      }
      if (truncateHistory && Array.isArray(data.history)) {
        this.history = data.history as ChatHistoryItem[];
      }
      this.streamRenderer.invalidateHistory();
      this.renderConversation();
      this.renderCheckpointTimeline();
      const firstLine = String(data.summary ?? `⏪ Rewound to ${checkpointId}.`).split("\n")[0];
      const chatNote = data.historyTruncated ? ` · Chat trimmed (${data.removedMessages ?? 0} msg)` : "";
      this.showToast(`${firstLine}${chatNote}`, false);
    } catch (err) {
      this.showToast(formatError(err), true);
    } finally {
      this.isRestoringCheckpoint = false;
    }
  }

  private toggleCheckpointDrawer(open: boolean): void {
    this.isCheckpointDrawerOpen = open;
    this.checkpointDrawerEl.classList.toggle("hidden", !open);
    this.checkpointsToggleBtnEl.classList.toggle("btnActive", open);
    if (open) {
      void this.loadCheckpointTimeline();
    }
  }

  private async loadCheckpointTimeline(): Promise<void> {
    this.checkpointListEl.innerHTML = `<div class="checkpointEmpty">🔄 Loading checkpoints...</div>`;
    try {
      const data = await this.bridge.callServer("appListCheckpoints", {
        workspacePath: this.activeWorkspace,
      });
      if (data.checkpointMap && typeof data.checkpointMap === "object") {
        this.checkpointMap = data.checkpointMap as Record<string, CheckpointUiState>;
      }
      this.checkpointTimeline = Array.isArray(data.checkpoints)
        ? (data.checkpoints as CheckpointTimelineItem[])
        : [];
      this.renderCheckpointTimeline();
    } catch (err) {
      this.checkpointListEl.innerHTML = `<div class="checkpointEmpty">❌ ${formatError(err)}</div>`;
    }
  }

  private renderCheckpointTimeline(): void {
    this.checkpointListEl.innerHTML = "";
    if (this.checkpointTimeline.length === 0) {
      const empty = document.createElement("div");
      empty.className = "checkpointEmpty";
      empty.textContent = "ℹ️ No checkpoints yet. Checkpoints are created automatically when T-Gravity modifies files.";
      this.checkpointListEl.appendChild(empty);
      return;
    }

    for (const item of this.checkpointTimeline) {
      const row = document.createElement("div");
      row.className = `checkpointRow ${item.reverted ? "reverted" : ""}`;

      const meta = document.createElement("div");
      meta.className = "checkpointRowMeta";
      const titleLine = document.createElement("div");
      titleLine.className = "checkpointRowTitle";
      const kindIcon = item.kind === "redo_safety" ? "↪️ Redo Backup" : "📌 Turn";
      const statusTag = item.reverted ? "reverted" : item.status;
      titleLine.textContent = `${kindIcon} · ${item.fileCount ?? 0} file(s) · ${statusTag}`;
      meta.appendChild(titleLine);

      if (item.promptPreview) {
        const sub = document.createElement("div");
        sub.className = "checkpointRowPreview";
        sub.textContent = item.promptPreview;
        meta.appendChild(sub);
      }

      const actions = document.createElement("div");
      actions.className = "checkpointRowActions";

      if (item.kind === "turn") {
        const uiEntry = this.checkpointMap[item.id];
        if (!item.reverted) {
          const revertBtn = document.createElement("button");
          revertBtn.type = "button";
          revertBtn.className = "btn checkpointBtn";
          revertBtn.textContent = "↩️ Revert";
          revertBtn.title = `Revert only checkpoint ${item.id}`;
          revertBtn.addEventListener("click", () => {
            void this.restoreCheckpoint(item.id, false);
          });
          actions.appendChild(revertBtn);

          const rewindBtn = document.createElement("button");
          rewindBtn.type = "button";
          rewindBtn.className = "btn checkpointBtn";
          rewindBtn.textContent = "⏪ Rewind here";
          rewindBtn.title = `Chain-rewind ${item.id} and all newer active turns in reverse order`;
          rewindBtn.addEventListener("click", () => {
            void this.rewindToCheckpoint(item.id);
          });
          actions.appendChild(rewindBtn);
        } else if (uiEntry?.redoCheckpointId) {
          const redoId = uiEntry.redoCheckpointId;
          const redoBtn = document.createElement("button");
          redoBtn.type = "button";
          redoBtn.className = "btn checkpointBtn";
          redoBtn.textContent = "↪️ Redo";
          redoBtn.title = `Reapply from safety backup ${redoId}`;
          redoBtn.addEventListener("click", () => {
            void this.restoreCheckpoint(redoId, true);
          });
          actions.appendChild(redoBtn);
        }
      } else {
        const restoreBackupBtn = document.createElement("button");
        restoreBackupBtn.type = "button";
        restoreBackupBtn.className = "btn checkpointBtn";
        restoreBackupBtn.textContent = "↪️ Restore";
        restoreBackupBtn.title = `Restore safety backup ${item.id}`;
        restoreBackupBtn.addEventListener("click", () => {
          void this.restoreCheckpoint(item.id, true);
        });
        actions.appendChild(restoreBackupBtn);
      }

      row.appendChild(meta);
      row.appendChild(actions);
      this.checkpointListEl.appendChild(row);
    }
  }

  private async attachLatestToMainChat(): Promise<void> {
    const latest = this.getLatestAssistantText();
    if (!latest) {
      this.showToast("⚠️ No T-Gravity output available to attach yet.", true);
      return;
    }
    try {
      await this.bridge.attachModelContext(this.config.activeModel, latest);
      this.showToast("📎 Attached latest T-Gravity reply as context for your next message.", false);
    } catch (err) {
      this.showToast(`❌ Failed to attach context: ${formatError(err)}`, true);
    }
  }

  private async sendLatestToMainChat(): Promise<void> {
    const latest = this.getLatestAssistantText();
    if (!latest) {
      this.showToast("⚠️ No T-Gravity output available to send yet.", true);
      return;
    }
    try {
      await this.bridge.sendMessageToMainChat(this.config.activeModel, latest);
      this.showToast("💬 Sent result to main chat.", false);
    } catch (err) {
      this.showToast(`❌ Failed to send to main chat: ${formatError(err)}`, true);
    }
  }

  private applySnapshot(snapshot: StateSnapshot): void {
    if (snapshot.config) {
      this.config = snapshot.config;
    }
    if (snapshot.health) {
      this.health = snapshot.health;
    }
    if (Array.isArray(snapshot.history)) {
      this.history = snapshot.history;
    }
    if (typeof snapshot.activeWorkspace === "string") {
      this.activeWorkspace = snapshot.activeWorkspace;
    }
    if (typeof snapshot.workspaceUpdatedAt === "number") {
      this.lastWorkspaceUpdatedAt = snapshot.workspaceUpdatedAt;
    }
    if (Array.isArray(snapshot.recentWorkspaces)) {
      this.recentWorkspaces = snapshot.recentWorkspaces;
    }
    if (snapshot.checkpointMap && typeof snapshot.checkpointMap === "object") {
      this.checkpointMap = snapshot.checkpointMap;
    }
    if (snapshot.error) {
      this.showToast(snapshot.error, true);
    }

    this.renderControls();
    this.renderTelemetryBar();
    if (
      !this.activeTask &&
      !this.isStartingTask &&
      snapshot.activeExternalTask &&
      snapshot.activeExternalTask.status === "running"
    ) {
      this.activeTask = snapshot.activeExternalTask;
      this.setRunningUi(true);
      this.startPollingTask(this.activeTask.taskId);
    }
    this.renderConversation();
  }

  private renderControls(): void {
    const workspaceOptions = [...this.recentWorkspaces];
    if (this.activeWorkspace && !workspaceOptions.includes(this.activeWorkspace)) {
      workspaceOptions.unshift(this.activeWorkspace);
    }
    this.workspaceSelectEl.innerHTML = "";
    const autoOpt = document.createElement("option");
    autoOpt.value = "__auto__";
    autoOpt.textContent = "🆕 New / Auto-Detect";
    autoOpt.title = "Wait for next main-chat message to auto-link a new project without touching old projects";
    autoOpt.selected = this.isWaitingForNewWorkspace || workspaceOptions.length === 0;
    this.workspaceSelectEl.appendChild(autoOpt);

    for (const wsPath of workspaceOptions) {
      const opt = document.createElement("option");
      opt.value = wsPath;
      const folderName = wsPath.replace(/\\/g, "/").split("/").filter(Boolean).pop() || wsPath;
      opt.textContent = `📁 ${folderName}`;
      opt.title = wsPath;
      opt.selected = !this.isWaitingForNewWorkspace && wsPath === this.activeWorkspace;
      this.workspaceSelectEl.appendChild(opt);
    }
    this.workspaceSelectEl.title = this.isWaitingForNewWorkspace
      ? "Waiting for main-chat message to auto-link new project"
      : `Active project: ${this.activeWorkspace}`;

    this.statusBadgeEl.textContent = this.health.isOnline ? "🟢 Connected" : "🔴 Offline";
    this.statusBadgeEl.classList.toggle("online", this.health.isOnline);
    this.statusBadgeEl.classList.toggle("offline", !this.health.isOnline);
    this.statusBadgeEl.title = this.health.message;

    if (this.config.isLocalModeEnabled) {
      this.localModeBtnEl.textContent = "🟢 Local Mode: ON";
      this.localModeBtnEl.classList.add("btnActive");
    } else {
      this.localModeBtnEl.textContent = "⚪ Local Mode: OFF";
      this.localModeBtnEl.classList.remove("btnActive");
    }

    this.permissionSelectEl.value = this.config.permissionMode;
    const thinkStyle = this.config.thinkingStyle ?? "concise";
    this.thinkingBtnEl.textContent = this.config.enableThinking
      ? thinkStyle === "concise"
        ? "🧠 Thinking: Concise"
        : "🧠 Thinking: Detailed"
      : "🧠 Thinking: Off";
    this.thinkingBtnEl.classList.toggle("btnActive", this.config.enableThinking);

    const microMode = this.config.microStepMode ?? "auto";
    const autoActive = isSmallModelForMicroStep(this.config.activeModel);
    const microEffectivelyOn = microMode === "on" || (microMode === "auto" && autoActive);
    if (microMode === "auto") {
      this.microStepBtnEl.textContent = autoActive ? "🧩 Micro: Auto (ON)" : "🧩 Micro: Auto (OFF)";
      this.microStepBtnEl.title = autoActive
        ? `Micro-Step Thinking Loop is auto-enabled for ${this.config.activeModel} (≤ 9B). Click to cycle Auto → On → Off.`
        : `Micro-Step Thinking Loop is auto-skipped for ${this.config.activeModel} (> 9B). Click to enable (On) or keep Off.`;
    } else if (microMode === "on") {
      this.microStepBtnEl.textContent = "🧩 Micro: ON";
      this.microStepBtnEl.title = "Micro-Step Thinking Loop forced ON for all models (including 14B+). Click to turn Off.";
    } else {
      this.microStepBtnEl.textContent = "🧩 Micro: OFF";
      this.microStepBtnEl.title = "Micro-Step Thinking Loop disabled for all models. Click to return to Auto.";
    }
    this.microStepBtnEl.classList.toggle("btnActive", microEffectivelyOn);

    const knownModels = [...(this.health.models ?? [])].sort((a, b) => {
      const thinkDiff = Number(Boolean(b.supportsThinking)) - Number(Boolean(a.supportsThinking));
      if (thinkDiff !== 0) {
        return thinkDiff;
      }
      return (a.sizeBytes ?? 0) - (b.sizeBytes ?? 0);
    });
    const modelMap = new Map<string, OllamaModelInfo>();
    for (const item of knownModels) {
      modelMap.set(item.name, item);
    }

    const modelNames = knownModels.map((m) => m.name);
    if (this.config.activeModel && !modelNames.includes(this.config.activeModel)) {
      modelNames.unshift(this.config.activeModel);
    }

    const activeInfo = modelMap.get(this.config.activeModel);
    if (activeInfo && activeInfo.supportsThinking === false) {
      this.thinkingBtnEl.title =
        "⚠️ Active model has no native thinking. Switch to a 🧠 Thinking model (e.g. qwen3.5:4b) for plan-before-edit accuracy.";
    } else {
      this.thinkingBtnEl.title = "Toggle model reasoning (thinking) with automatic Think → Act cap";
    }

    this.modelSelectEl.innerHTML = "";
    for (const modelName of modelNames) {
      const info = modelMap.get(modelName);
      const opt = document.createElement("option");
      opt.value = modelName;
      opt.textContent = formatModelOptionLabel(modelName, info);
      opt.selected = modelName === this.config.activeModel;
      this.modelSelectEl.appendChild(opt);
    }
  }

  private renderApprovalBox(): void {
    const pending = this.activeTask?.pendingApproval;
    if (!pending || this.activeTask?.status !== "awaitingApproval") {
      this.approvalCardEl.classList.add("hidden");
      return;
    }
    const cmdText = String(pending.arguments?.command ?? JSON.stringify(pending.arguments));
    this.approvalCommandEl.textContent = cmdText;
    this.approvalCardEl.classList.remove("hidden");
  }

  private renderTelemetryBar(): void {
    const metrics =
      this.activeTask?.metrics && Object.keys(this.activeTask.metrics).length > 0
        ? this.activeTask.metrics
        : this.lastMetrics;

    const tps = Number(metrics.tokensPerSec ?? 0);
    this.speedStatEl.textContent = tps > 0 ? `⚡ ${tps.toFixed(1)} tok/s` : "⚡ — tok/s";

    const ctxLimit = Number(metrics.contextLength || this.config.contextLength || 16384);
    const usedTokens = Number(metrics.usedTokens ?? (metrics.promptTokens ?? 0) + (metrics.evalTokens ?? 0));
    const fillPct =
      metrics.contextFillPct !== undefined
        ? Number(metrics.contextFillPct)
        : usedTokens > 0 && ctxLimit > 0
          ? Math.min(100, Math.round((usedTokens / ctxLimit) * 1000) / 10)
          : 0;

    if (usedTokens > 0) {
      this.ctxStatEl.textContent = `📏 Ctx ${formatCompactTokens(usedTokens)} / ${formatCompactTokens(ctxLimit)} (${Math.round(fillPct)}%)`;
    } else {
      this.ctxStatEl.textContent = `📏 Ctx 0 / ${formatCompactTokens(ctxLimit)}`;
    }
    this.ctxBarFillEl.style.width = `${Math.min(100, Math.max(0, fillPct))}%`;
    this.ctxBarFillEl.classList.toggle("warn", fillPct >= 65 && fillPct < 85);
    this.ctxBarFillEl.classList.toggle("danger", fillPct >= 85);

    const runningList = this.health.runningModels ?? [];
    const activeLoaded =
      runningList.find((m) => m.name === this.config.activeModel) ?? runningList[0] ?? null;

    this.vramPillEl.classList.remove("gpuFull", "gpuPartial", "cpuOnly");
    if (!this.health.isOnline) {
      this.vramPillEl.textContent = "🔴 Ollama offline";
      this.vramPillEl.title = "Ollama server is not reachable.";
    } else if (!activeLoaded) {
      this.vramPillEl.textContent = "⚪ VRAM idle";
      this.vramPillEl.title = "No model is currently resident in Ollama VRAM (/api/ps).";
    } else {
      const gpuPct = Number(activeLoaded.gpuPercent ?? 0);
      const vramGb = activeLoaded.sizeVramBytes ? (activeLoaded.sizeVramBytes / 1024 ** 3).toFixed(1) : "";
      const label = activeLoaded.offloadLabel || `${gpuPct}% GPU`;
      if (gpuPct >= 99) {
        this.vramPillEl.classList.add("gpuFull");
        this.vramPillEl.textContent = vramGb ? `🎮 ${label} (${vramGb} GB)` : `🎮 ${label}`;
        this.vramPillEl.title = `${activeLoaded.name} fits 100% in GPU VRAM for maximum speed.`;
      } else if (gpuPct <= 0) {
        this.vramPillEl.classList.add("cpuOnly");
        this.vramPillEl.textContent = `🐢 ${label}`;
        this.vramPillEl.title = `${activeLoaded.name} is running entirely on CPU RAM. Switch to a smaller model or lower num_ctx.`;
      } else {
        this.vramPillEl.classList.add("gpuPartial");
        this.vramPillEl.textContent = vramGb ? `⚠️ ${label} (${vramGb} GB VRAM)` : `⚠️ ${label}`;
        this.vramPillEl.title = `${activeLoaded.name} is partially offloaded to CPU RAM. Lower num_ctx (e.g. 8192) or use a 4B model for 100% GPU speed.`;
      }
    }
  }

  private renderConversation(): void {
    this.streamRenderer.render(
      this.history,
      this.activeTask,
      this.config.activeModel,
      this.checkpointMap,
      this.activeWorkspace,
    );
  }

  private setRunningUi(isRunning: boolean): void {
    this.sendBtnEl.disabled = isRunning;
    this.stopBtnEl.classList.toggle("hidden", !isRunning);
  }

  private showToast(message: string, isError: boolean): void {
    this.toastBannerEl.textContent = message;
    this.toastBannerEl.classList.toggle("error", isError);
    this.toastBannerEl.classList.remove("hidden");
    window.setTimeout(() => {
      if (this.toastBannerEl.textContent === message) {
        this.toastBannerEl.classList.add("hidden");
      }
    }, 5000);
  }
}

const panelApp = new TGravityPanelApp();
void panelApp.initialize();
