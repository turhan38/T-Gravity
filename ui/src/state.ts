// Shared state types, defaults, and model-formatting helpers for T-Gravity UI

export const APP_NAME = "T-Gravity";
export const APP_VERSION = "1.1.0";
export const POLL_INTERVAL_MS = 250;
export const HOOK_WATCH_INTERVAL_MS = 1000;

export interface OllamaModelInfo {
  name: string;
  sizeBytes?: number;
  parameterSize?: string;
  family?: string;
  capabilities?: string[];
  supportsThinking?: boolean;
  supportsTools?: boolean;
  vramTier?: string;
}

export interface LocalAiConfig {
  ollamaBaseUrl: string;
  activeModel: string;
  isLocalModeEnabled: boolean;
  permissionMode: "chatOnly" | "safeEdit" | "fullAgent";
  routingMode: "manual" | "alwaysLocal" | "smartAuto";
  enableThinking: boolean;
  thinkingStyle?: "concise" | "detailed";
  maxThinkingChars?: number;
  maxThinkingSeconds?: number;
  microStepMode?: "auto" | "on" | "off";
  contextLength: number;
  temperature: number;
  defaultWorkspacePath: string;
}

export interface RunningModelInfo {
  name: string;
  sizeBytes?: number;
  sizeVramBytes?: number;
  gpuPercent?: number;
  offloadLabel?: string;
  contextLength?: number;
}

export interface TelemetryMetrics {
  promptTokens?: number;
  evalTokens?: number;
  usedTokens?: number;
  contextLength?: number;
  contextFillPct?: number;
  tokensPerSec?: number;
  promptEvalMs?: number;
  totalMs?: number;
}

export interface HealthSnapshot {
  isOnline: boolean;
  models: OllamaModelInfo[];
  runningModels?: RunningModelInfo[];
  message: string;
}

export interface ToolLogEntry {
  toolName?: string;
  summary?: string;
  ok?: boolean | null;
}

export interface ChangedFileEntry {
  path?: string;
  action?: string;
  diff?: string;
}

export interface CheckpointUiState {
  id: string;
  reverted: boolean;
  status?: string;
  redoCheckpointId?: string;
  fileCount?: number;
  hadShellCommands?: boolean;
}

export interface CheckpointTimelineItem {
  id: string;
  kind: "turn" | "redo_safety";
  sourceCheckpointId?: string;
  status: string;
  reverted: boolean;
  createdAt?: string;
  model?: string;
  promptPreview?: string;
  hadShellCommands?: boolean;
  filePaths?: string[];
  fileCount?: number;
}

export interface ChatHistoryItem {
  id?: string;
  role: "user" | "assistant";
  source?: string;
  content: string;
  thinking?: string;
  toolLogs?: ToolLogEntry[];
  changedFiles?: ChangedFileEntry[];
  model?: string;
  checkpointId?: string;
}

export interface ActiveTaskState {
  taskId: string;
  source?: string;
  prompt: string;
  model: string;
  status: "running" | "awaitingApproval" | "completed" | "cancelled" | "error";
  replyText: string;
  thinkingText: string;
  toolLogs: ToolLogEntry[];
  changedFiles: ChangedFileEntry[];
  pendingApproval: { toolName: string; arguments: Record<string, unknown> } | null;
  error: string;
  metrics?: TelemetryMetrics;
  checkpointId?: string;
}

export interface StateSnapshot {
  config?: LocalAiConfig;
  health?: HealthSnapshot;
  history?: ChatHistoryItem[];
  activeWorkspace?: string;
  recentWorkspaces?: string[];
  workspaceUpdatedAt?: number;
  activeExternalTask?: ActiveTaskState | null;
  checkpointMap?: Record<string, CheckpointUiState>;
  error?: string;
}

export function createDefaultConfig(): LocalAiConfig {
  return {
    ollamaBaseUrl: "http://localhost:11434",
    activeModel: "gemma4:e4b",
    isLocalModeEnabled: false,
    permissionMode: "safeEdit",
    routingMode: "manual",
    enableThinking: true,
    thinkingStyle: "concise",
    maxThinkingChars: 1200,
    maxThinkingSeconds: 40,
    microStepMode: "auto",
    contextLength: 16384,
    temperature: 0.2,
    defaultWorkspacePath: "",
  };
}

export function createDefaultHealth(): HealthSnapshot {
  return {
    isOnline: false,
    models: [],
    runningModels: [],
    message: "🔄 Checking connection...",
  };
}

export function formatCompactTokens(count: number): string {
  if (count >= 1000) {
    return `${(count / 1000).toFixed(1)}K`;
  }
  return String(Math.max(0, Math.round(count)));
}

export function isSmallModelForMicroStep(modelName: string): boolean {
  const clean = (modelName || "").trim();
  if (!clean) {
    return false;
  }
  const matches = [...clean.matchAll(/(?:^|[:\-_])(\d+(?:\.\d+)?)\s*b(?:\b|[-_])/gi)];
  if (matches.length > 0) {
    const paramB = Number.parseFloat(matches[matches.length - 1][1]);
    if (!Number.isNaN(paramB)) {
      return paramB <= 9.0;
    }
  }
  const lower = clean.toLowerCase();
  return ["mini", "nano", "tiny", "small", "lite"].some((hint) => lower.includes(hint));
}

export function formatModelOptionLabel(modelName: string, info?: OllamaModelInfo): string {
  if (!info) {
    return modelName;
  }
  const badges: string[] = [];
  if (info.supportsThinking) {
    badges.push("🧠 Thinking");
  } else if (info.supportsTools) {
    badges.push("🛠️ Tools");
  }
  if (info.vramTier) {
    badges.push(`⚡ ${info.vramTier}`);
  }
  return badges.length > 0 ? `${modelName} · ${badges.join(" · ")}` : modelName;
}

export function formatError(err: unknown): string {
  if (err instanceof Error) {
    return err.message;
  }
  return String(err);
}
