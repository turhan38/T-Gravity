// Settings Drawer controller (configuration form + one-click Ollama model pulling)
import type { LocalAiConfig } from "./state";

export interface SettingsDrawerCallbacks {
  getConfig: () => LocalAiConfig;
  onSaveConfig: (updates: Partial<LocalAiConfig>) => Promise<void>;
  onPullModel: (modelName: string) => Promise<void>;
  onToast: (message: string, isError: boolean) => void;
}

export class SettingsDrawerController {
  private readonly drawerEl: HTMLElement;
  private readonly ollamaUrlInputEl: HTMLInputElement;
  private readonly workspaceInputEl: HTMLInputElement;
  private readonly contextLengthSelectEl: HTMLSelectElement;
  private readonly temperatureInputEl: HTMLInputElement;
  private readonly maxThinkingCharsInputEl: HTMLInputElement;
  private readonly maxThinkingSecondsInputEl: HTMLInputElement;
  private readonly thinkingStyleSelectEl: HTMLSelectElement;
  private readonly microStepModeSelectEl: HTMLSelectElement;
  private readonly routingSelectEl: HTMLSelectElement;
  private readonly pullModelInputEl: HTMLInputElement;
  private readonly pullModelBtnEl: HTMLButtonElement;
  private readonly saveSettingsBtnEl: HTMLButtonElement;
  private readonly closeSettingsBtnEl: HTMLButtonElement;
  private readonly callbacks: SettingsDrawerCallbacks;

  public isOpen = false;
  public isPullingModel = false;

  constructor(mustGetEl: (id: string) => HTMLElement, callbacks: SettingsDrawerCallbacks) {
    this.callbacks = callbacks;
    this.drawerEl = mustGetEl("settingsDrawer");
    this.ollamaUrlInputEl = mustGetEl("ollamaUrlInput") as HTMLInputElement;
    this.workspaceInputEl = mustGetEl("workspaceInput") as HTMLInputElement;
    this.contextLengthSelectEl = mustGetEl("contextLengthSelect") as HTMLSelectElement;
    this.temperatureInputEl = mustGetEl("temperatureInput") as HTMLInputElement;
    this.maxThinkingCharsInputEl = mustGetEl("maxThinkingCharsInput") as HTMLInputElement;
    this.maxThinkingSecondsInputEl = mustGetEl("maxThinkingSecondsInput") as HTMLInputElement;
    this.thinkingStyleSelectEl = mustGetEl("thinkingStyleSelect") as HTMLSelectElement;
    this.microStepModeSelectEl = mustGetEl("microStepModeSelect") as HTMLSelectElement;
    this.routingSelectEl = mustGetEl("routingSelect") as HTMLSelectElement;
    this.pullModelInputEl = mustGetEl("pullModelInput") as HTMLInputElement;
    this.pullModelBtnEl = mustGetEl("pullModelBtn") as HTMLButtonElement;
    this.saveSettingsBtnEl = mustGetEl("saveSettingsBtn") as HTMLButtonElement;
    this.closeSettingsBtnEl = mustGetEl("closeSettingsBtn") as HTMLButtonElement;

    this.bindEvents();
  }

  private bindEvents(): void {
    this.closeSettingsBtnEl.addEventListener("click", () => {
      this.toggle(false);
    });

    this.saveSettingsBtnEl.addEventListener("click", () => {
      void this.saveFromForm();
    });

    this.pullModelBtnEl.addEventListener("click", () => {
      void this.pullRequestedModel();
    });

    const presetButtons = document.querySelectorAll<HTMLButtonElement>(".chipBtn[data-preset]");
    presetButtons.forEach((chip) => {
      chip.addEventListener("click", () => {
        const presetValue = chip.getAttribute("data-preset") ?? "";
        this.pullModelInputEl.value = presetValue;
      });
    });
  }

  public toggle(open: boolean): void {
    this.isOpen = open;
    this.drawerEl.classList.toggle("hidden", !open);
    if (open) {
      const cfg = this.callbacks.getConfig();
      this.ollamaUrlInputEl.value = cfg.ollamaBaseUrl;
      this.workspaceInputEl.value = cfg.defaultWorkspacePath;
      this.contextLengthSelectEl.value = String(cfg.contextLength || 16384);
      this.temperatureInputEl.value = String(cfg.temperature ?? 0.2);
      this.maxThinkingCharsInputEl.value = String(cfg.maxThinkingChars ?? 1200);
      this.maxThinkingSecondsInputEl.value = String(cfg.maxThinkingSeconds ?? 40);
      this.thinkingStyleSelectEl.value = cfg.thinkingStyle ?? "concise";
      this.microStepModeSelectEl.value = cfg.microStepMode ?? "auto";
      this.routingSelectEl.value = cfg.routingMode;
    }
  }

  private async saveFromForm(): Promise<void> {
    const parsedCtx = Number.parseInt(this.contextLengthSelectEl.value, 10) || 16384;
    const parsedTemp = Number.parseFloat(this.temperatureInputEl.value);
    const safeTemp = Number.isNaN(parsedTemp) ? 0.2 : parsedTemp;
    const parsedThinkChars = Number.parseInt(this.maxThinkingCharsInputEl.value, 10) || 1200;
    const parsedThinkSecs = Number.parseInt(this.maxThinkingSecondsInputEl.value, 10) || 40;

    await this.callbacks.onSaveConfig({
      ollamaBaseUrl: this.ollamaUrlInputEl.value.trim(),
      defaultWorkspacePath: this.workspaceInputEl.value.trim(),
      contextLength: parsedCtx,
      temperature: safeTemp,
      maxThinkingChars: parsedThinkChars,
      maxThinkingSeconds: parsedThinkSecs,
      thinkingStyle: this.thinkingStyleSelectEl.value as LocalAiConfig["thinkingStyle"],
      microStepMode: this.microStepModeSelectEl.value as LocalAiConfig["microStepMode"],
      routingMode: this.routingSelectEl.value as LocalAiConfig["routingMode"],
    });
    this.toggle(false);
  }

  private async pullRequestedModel(): Promise<void> {
    if (this.isPullingModel) {
      return;
    }
    const targetModel = this.pullModelInputEl.value.trim();
    if (!targetModel) {
      this.callbacks.onToast("⚠️ Enter a model name to pull (e.g. qwen3.5:4b).", true);
      return;
    }

    this.isPullingModel = true;
    this.pullModelBtnEl.disabled = true;
    this.pullModelBtnEl.textContent = "⏳ Pulling...";
    try {
      await this.callbacks.onPullModel(targetModel);
      this.pullModelInputEl.value = "";
    } finally {
      this.isPullingModel = false;
      this.pullModelBtnEl.disabled = false;
      this.pullModelBtnEl.textContent = "📥 Pull Model";
    }
  }
}
