// Antigravity MCP App host bridge (connection, theme sync, typed tool calls, and chat bridge)
import {
  App,
  applyDocumentTheme,
  applyHostStyleVariables,
  type McpUiHostContext,
} from "@modelcontextprotocol/ext-apps";
import { APP_NAME, APP_VERSION, type StateSnapshot } from "./state";

export interface BridgeCapabilities {
  canAttachContext: boolean;
  canSendMessage: boolean;
}

export class McpBridge {
  private readonly app: App;

  constructor() {
    this.app = new App({ name: APP_NAME, version: APP_VERSION }, {});
  }

  public async connect(onSnapshot: (snapshot: StateSnapshot) => void): Promise<BridgeCapabilities> {
    this.app.ontoolresult = (result) => {
      const payload = (result?.structuredContent ?? {}) as StateSnapshot;
      onSnapshot(payload);
    };

    this.app.onhostcontextchanged = (ctx) => {
      this.applyHostTheme(ctx);
    };

    await this.app.connect();
    this.applyHostTheme(this.app.getHostContext());

    const caps = this.app.getHostCapabilities();
    return {
      canAttachContext: Boolean(caps?.updateModelContext),
      canSendMessage: Boolean(caps?.message),
    };
  }

  private applyHostTheme(ctx: McpUiHostContext | undefined): void {
    if (!ctx) {
      return;
    }
    if (ctx.theme) {
      applyDocumentTheme(ctx.theme);
    }
    if (ctx.styles?.variables) {
      applyHostStyleVariables(ctx.styles.variables);
    }
  }

  public async callServer(name: string, args: Record<string, unknown>): Promise<Record<string, unknown>> {
    const response = await this.app.callServerTool({ name, arguments: args });
    const structured = (response?.structuredContent ?? {}) as Record<string, unknown>;
    if (response?.isError) {
      const firstBlock = response.content?.[0];
      const blockText =
        firstBlock && typeof firstBlock === "object" && "text" in firstBlock
          ? (firstBlock as { text?: unknown }).text
          : undefined;
      const errorText = String(structured.error ?? blockText ?? "❌ Operation failed.");
      throw new Error(errorText);
    }
    return structured;
  }

  public async attachModelContext(modelName: string, content: string): Promise<void> {
    await this.app.updateModelContext({
      content: [
        {
          type: "text",
          text: `T-Gravity Local Output (${modelName}):\n\n${content}`,
        },
      ],
    });
  }

  public async sendMessageToMainChat(modelName: string, content: string): Promise<void> {
    await this.app.sendMessage({
      role: "user",
      content: [
        {
          type: "text",
          text: `Result from T-Gravity (${modelName}):\n\n${content}`,
        },
      ],
    });
  }
}
