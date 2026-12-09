import { Argument, Command } from "commander";
import { metaClawCommand, type MetaClawCommandOptions } from "../commands/metaclaw.js";
import { runChannels } from "../channels/channel-runner.js";
import {
  PROVIDER_OPTION_TEXT,
  parseProviderValue,
} from "../metaclaw/provider-config.js";
import type { MetaClawProvider } from "../metaclaw/parser.js";
import { resolvePythonRuntime } from "../metaclaw/python-runtime.js";

/**
 * Resolve the project path: explicit flag > METACLAW_INSTALL_DIR env > cwd.
 * If running inside a pkg exe with no project set and no env var, returns undefined
 * so the caller can suggest `metaclaw install`.
 */
function resolveProjectPath(explicit: string | undefined): string | undefined {
  if (explicit?.trim()) return explicit.trim();
  const envDir = process.env.METACLAW_INSTALL_DIR;
  if (envDir) return envDir;
  return undefined;
}

function resolveProvider(raw: string | undefined): MetaClawProvider {
  return parseProviderValue(raw) ?? "none";
}

function resolveFlaskPort(raw: string | undefined): number {
  const parsed = Number.parseInt((raw ?? process.env.METACLAW_FLASK_PORT ?? "").trim(), 10);
  return Number.isFinite(parsed) && parsed > 0 ? parsed : 8505;
}

// Share runtime configuration while leaving each subcommand in charge of its
// own prompt. Root-only machine/desktop modes must not replace that dispatch.
function runtimeCommandOptions(opts: Record<string, unknown>): MetaClawCommandOptions {
  return {
    project: opts.project as string | undefined,
    provider: opts.provider as string | undefined,
    model: opts.model as string | undefined,
    anthropicApiKey: opts.anthropicApiKey as string | undefined,
    openaiApiKey: opts.openaiApiKey as string | undefined,
    flaskApp: opts.flaskApp as string | undefined,
    flaskPort: opts.flaskPort as string | undefined,
    flaskCondaEnv: opts.flaskCondaEnv as string | undefined,
    flaskPython: opts.flaskPython as string | undefined,
    tray: opts.tray as boolean | undefined,
    overlay: opts.overlay as boolean | undefined,
    notifyInterval: opts.notifyInterval as string | undefined,
  };
}

export function registerMetaClawCommands(program: Command): void {
  // Default action: REPL or --prompt one-shot
  program
    .option("-p, --project <path>", "MetaClaw project root or legacy Code-layout root directory (default: current directory)")
    .option("--provider <name>", `LLM provider: ${PROVIDER_OPTION_TEXT} (default: none)`, "none")
    .option("--model <name>", "Model name override (e.g. claude-sonnet-4-20250514)")
    .option("--prompt <text>", "Run one command non-interactively and exit")
    .option("--non-interactive", "Exit after --prompt instead of starting the REPL", false)
    .option("--desktop-mode", "Run as the persistent desktop app instead of opening the REPL", false)
    .option("--tray", "Show MetaClaw in the Windows system tray (default on interactive Windows runs)", false)
    .option("--flask-app <path>", "Path to app.py if auto-detection should be overridden")
    .option("--flask-port <port>", "Flask server port (default: METACLAW_FLASK_PORT or 8505)")
    .option("--flask-conda-env <name>", "Conda env for Flask; pass an empty value for direct Python (default: metaclawsim)")
    .option("--flask-python <cmd>", "Python executable/command; disables implicit Conda unless a Conda env is explicitly set")
    .option("--anthropic-api-key <key>", "Anthropic API key (or set ANTHROPIC_API_KEY in .env)")
    .option("--openai-api-key <key>", "OpenAI API key (or set OPENAI_API_KEY in .env)")
    .option("--overlay", "Enable always-on-top overlay window (or set METACLAW_OVERLAY=1 in .env)", false)
    .option("--notify-interval <min>", "Status notification interval in minutes (default: 5)", "5")
    .option("--queue-audit-yaml <yaml>", "Internal YAML queue-audit payload (machine mode)")
    .option("--queue-audit-json <yaml>", "Deprecated queue-audit input alias; emits YAML")
    .option("--execute-queue-plan-yaml <yaml>", "Internal YAML queued-plan execution payload (machine mode)")
    .option("--execute-queue-plan-json <yaml>", "Deprecated queued-plan input alias")
    .action(async (opts) => {
      const projectPath = resolveProjectPath(opts.project as string | undefined);
      if (!projectPath) {
        // No project specified and no METACLAW_INSTALL_DIR — check if we should suggest install
        const inPkg = (process as NodeJS.Process & { pkg?: unknown }).pkg !== undefined;
        if (inPkg) {
          console.error(
            "No project directory specified and METACLAW_INSTALL_DIR is not set.\n" +
            "Run installer.exe first to set up MetaClaw, or use --project <path>.",
          );
          process.exit(1);
        }
        // In dev mode, fall back to cwd
      }
      await metaClawCommand({
        project: projectPath ?? (opts.project as string | undefined),
        provider: opts.provider as string | undefined,
        model: opts.model as string | undefined,
        prompt: opts.prompt as string | undefined,
        nonInteractive: opts.nonInteractive as boolean | undefined,
        desktopMode: opts.desktopMode as boolean | undefined,
        tray: opts.tray as boolean | undefined,
        flaskApp: opts.flaskApp as string | undefined,
        flaskPort: opts.flaskPort as string | undefined,
        flaskCondaEnv: opts.flaskCondaEnv as string | undefined,
        flaskPython: opts.flaskPython as string | undefined,
        anthropicApiKey: opts.anthropicApiKey as string | undefined,
        openaiApiKey: opts.openaiApiKey as string | undefined,
        overlay: opts.overlay as boolean | undefined,
        notifyInterval: opts.notifyInterval as string | undefined,
        queueAuditYaml: opts.queueAuditYaml as string | undefined,
        executeQueuePlanYaml: opts.executeQueuePlanYaml as string | undefined,
        queueAuditJson: opts.queueAuditJson as string | undefined,
        executeQueuePlanJson: opts.executeQueuePlanJson as string | undefined,
      });
    });

  // Helper: merge subcommand opts with root program opts (allows --project before subcommand)
  function mergeGlobal(subOpts: Record<string, unknown>): Record<string, unknown> {
    const global = program.opts() as Record<string, unknown>;
    // Subcommand's own opts take precedence over root opts
    const merged: Record<string, unknown> = {};
    for (const k of Object.keys(global)) {
      if (global[k] !== undefined) merged[k] = global[k];
    }
    for (const k of Object.keys(subOpts)) {
      if (subOpts[k] !== undefined) merged[k] = subOpts[k];
    }
    return merged;
  }

  // Subcommand: simulate <skill>
  program
    .command("simulate <skill>")
    .description("Dispatch a skill through its configured engine and evidence gates")
    .option("--project <path>", "MetaClaw project root or legacy Code-layout root directory")
    .option("--provider <name>", `LLM provider: ${PROVIDER_OPTION_TEXT}`)
    .option("--anthropic-api-key <key>", "Anthropic API key")
    .option("--flask-port <port>", "Flask server port (default: METACLAW_FLASK_PORT or 8505)")
    .option("--flask-conda-env <name>", "Conda env; pass an empty value for direct Python")
    .option("--flask-python <cmd>", "Python executable/command")
    .option("--freq <ghz>", "Override frequency in GHz")
    .option("--width <mm>", "Override cell width in mm")
    .option("--height <mm>", "Override cell height in mm")
    .option("--substrate <material>", "Override substrate material")
    .option("--metal <material>", "Override metal material")
    .action(async (skill: string, rawOpts) => {
      const opts = mergeGlobal(rawOpts as Record<string, unknown>);
      // Build inline params from flags
      const params: Record<string, string> = {};
      if (opts.freq) params.frequency_ghz = opts.freq as string;
      if (opts.width) params.cell_width = opts.width as string;
      if (opts.height) params.cell_height = opts.height as string;
      if (opts.substrate) params.substrate_material = opts.substrate as string;
      if (opts.metal) params.metal_material = opts.metal as string;

      const paramStr = Object.entries(params)
        .map(([k, v]) => `${k}=${v}`)
        .join(" ");
      const promptText = paramStr ? `simulate ${skill} ${paramStr}` : `simulate ${skill}`;

      await metaClawCommand({
        ...runtimeCommandOptions(opts),
        prompt: promptText,
      });
    });

  // Subcommand: paper-reproduce <paper>
  program
    .command("paper-reproduce <paper>")
    .description("Run the paper workflow from PDF/text or YAML metadata; save YAML artifacts")
    .option("--project <path>", "MetaClaw project root or legacy Code-layout root directory")
    .option("--provider <name>", `LLM provider: ${PROVIDER_OPTION_TEXT}`)
    .option("--model <name>", "Model name override for professor/reviewer consultations")
    .option("--anthropic-api-key <key>", "Anthropic API key")
    .option("--openai-api-key <key>", "OpenAI API key")
    .option("--flask-conda-env <name>", "Conda env; pass an empty value for direct Python")
    .option("--flask-python <cmd>", "Python executable/command")
    .option("--run-simulation", "Execute the matched skill through HFSS after routing", false)
    .action(async (paper: string, rawOpts) => {
      const opts = mergeGlobal(rawOpts as Record<string, unknown>);
      const flags: string[] = [];
      if (opts.runSimulation) {
        flags.push("run_simulation=true");
      }
      const promptText = `paper reproduce ${paper}${flags.length > 0 ? ` ${flags.join(" ")}` : ""}`;
      await metaClawCommand({
        ...runtimeCommandOptions(opts),
        prompt: promptText,
      });
    });

  // Subcommand: fabricate <skill>
  program
    .command("fabricate <skill>")
    .description("Export a fabrication model for a skill and optionally slice or print it")
    .option("--project <path>", "MetaClaw project root or legacy Code-layout root directory")
    .option("--flask-port <port>", "Flask server port (default: METACLAW_FLASK_PORT or 8505)")
    .option("--flask-conda-env <name>", "Conda env; pass an empty value for direct Python")
    .option("--flask-python <cmd>", "Python executable/command")
    .option("--freq <ghz>", "Override frequency in GHz")
    .option("--width <mm>", "Override cell width in mm")
    .option("--height <mm>", "Override cell height in mm")
    .action(async (skill: string, rawOpts) => {
      const opts = mergeGlobal(rawOpts as Record<string, unknown>);
      const params: Record<string, string> = {};
      if (opts.freq) params.frequency_ghz = opts.freq as string;
      if (opts.width) params.cell_width = opts.width as string;
      if (opts.height) params.cell_height = opts.height as string;

      const paramStr = Object.entries(params)
        .map(([k, v]) => `${k}=${v}`)
        .join(" ");
      const promptText = paramStr ? `fabricate ${skill} ${paramStr}` : `fabricate ${skill}`;

      await metaClawCommand({
        ...runtimeCommandOptions(opts),
        prompt: promptText,
      });
    });

  // Subcommand: list
  program
    .command("list")
    .description("List registered skills")
    .addArgument(new Argument("[what]", "Information to list").choices(["skills"]).default("skills"))
    .option("--project <path>", "MetaClaw project root or legacy Code-layout root directory")
    .action(async (_what: string | undefined, rawOpts) => {
      const opts = mergeGlobal(rawOpts as Record<string, unknown>);
      await metaClawCommand({
        ...runtimeCommandOptions(opts),
        prompt: "list skills",
      });
    });

  // Subcommand: status
  program
    .command("status")
    .description("Show MetaClaw and HFSS server state")
    .option("--project <path>", "MetaClaw project root or legacy Code-layout root directory")
    .option("--flask-port <port>", "Flask server port (default: METACLAW_FLASK_PORT or 8505)")
    .option("--flask-conda-env <name>", "Conda env; pass an empty value for direct Python")
    .option("--flask-python <cmd>", "Python executable/command")
    .action(async (rawOpts) => {
      const opts = mergeGlobal(rawOpts as Record<string, unknown>);
      await metaClawCommand({
        ...runtimeCommandOptions(opts),
        prompt: "status",
      });
    });

  // Subcommand: bot — start messaging channel bots (Telegram / WhatsApp / WeChat)
  program
    .command("bot")
    .description("Start remote-control bots (Telegram, WhatsApp, WeChat)")
    .option("--project <path>", "MetaClaw project root or legacy Code-layout root directory")
    .option("--provider <name>", `LLM provider: ${PROVIDER_OPTION_TEXT}`)
    .option("--flask-port <port>", "Flask server port (default: METACLAW_FLASK_PORT or 8505)")
    .option("--flask-conda-env <name>", "Conda env; pass an empty value for direct Python")
    .option("--flask-python <cmd>", "Python executable/command")
    .option("--telegram", "Force-enable Telegram bot (overrides .env)")
    .option("--whatsapp", "Force-enable WhatsApp bot (overrides .env)")
    .option("--wechat", "Force-enable WeChat bot (overrides .env)")
    .option("--openai-api-key <key>", "OpenAI API key")
    .option("--anthropic-api-key <key>", "Anthropic API key")
    .action(async (rawOpts) => {
      const opts = mergeGlobal(rawOpts as Record<string, unknown>);
      const projectPath = (opts.project as string | undefined)?.trim() || process.cwd();

      // --- Telegram ---
      const tgToken =
        process.env.METACLAW_TELEGRAM_TOKEN?.trim() || "";
      const tgAllowedRaw = process.env.METACLAW_TELEGRAM_ALLOWED_USERS?.trim() || "";
      const tgAllowedIds = tgAllowedRaw
        ? tgAllowedRaw.split(",").map((s) => parseInt(s.trim(), 10)).filter(Boolean)
        : [];

      // --- WhatsApp ---
      const waEnabled =
        (opts.whatsapp as boolean | undefined) ||
        process.env.METACLAW_WHATSAPP === "1";
      const waAllowedRaw = process.env.METACLAW_WHATSAPP_ALLOWED_NUMBERS?.trim() || "";
      const waAllowedNums = waAllowedRaw
        ? waAllowedRaw.split(",").map((s) => s.trim()).filter(Boolean)
        : [];

      // --- WeChat ---
      const wcEnabled =
        (opts.wechat as boolean | undefined) ||
        process.env.METACLAW_WECHAT === "1";
      const pythonRuntime = resolvePythonRuntime({
        condaEnv: opts.flaskCondaEnv as string | undefined,
        pythonCommand: opts.flaskPython as string | undefined,
      });

      await runChannels({
        engine: {
          projectPath,
          provider: resolveProvider(opts.provider as string | undefined),
          model: opts.model as string | undefined,
          openAiApiKey: (opts.openaiApiKey as string | undefined) || process.env.OPENAI_API_KEY,
          anthropicApiKey: (opts.anthropicApiKey as string | undefined) || process.env.ANTHROPIC_API_KEY,
          flaskScriptPath: opts.flaskApp as string | undefined,
          flaskPort: resolveFlaskPort(opts.flaskPort as string | undefined),
          flaskCondaEnv: opts.flaskCondaEnv as string | undefined,
          flaskPythonCommand: opts.flaskPython as string | undefined,
        },
        telegram: tgToken
          ? { token: tgToken, allowedUserIds: tgAllowedIds }
          : (opts.telegram as boolean | undefined)
          ? (() => { console.error("[Bot] --telegram requires METACLAW_TELEGRAM_TOKEN in .env"); process.exit(1); })()
          : undefined,
        whatsapp: waEnabled ? {
          enabled: true,
          allowedNumbers: waAllowedNums,
          reportNumber: process.env.METACLAW_WHATSAPP_REPORT_NUMBER?.trim() || undefined,
          reportIntervalMin: parseInt(process.env.METACLAW_WHATSAPP_REPORT_INTERVAL_MIN || "5", 10) || 5,
        } : undefined,
        wechat: wcEnabled
          ? {
              enabled: true,
              contact: process.env.METACLAW_WECHAT_CONTACT?.trim() || undefined,
              condaEnv: pythonRuntime.condaEnv,
              pythonCommand: pythonRuntime.pythonCommand,
            }
          : undefined,
      });
    });
}
