/**
 * Channel runner — starts one or more messaging bots connected to MetaClawEngine.
 * Called by `metaclaw bot`.
 */

import { MetaClawEngine, type MetaClawEngineConfig } from "../metaclaw/engine.js";
import { MetaClawTelegramBot } from "./telegram-bot.js";
import { MetaClawWeChatBot } from "./wechat-bot.js";
import { MetaClawWhatsAppBot } from "./whatsapp-bot.js";

export type ChannelRunnerConfig = {
  engine: MetaClawEngineConfig;

  telegram?: {
    token: string;
    allowedUserIds?: number[];
  };

  whatsapp?: {
    enabled: boolean;
    allowedNumbers?: string[];
    reportNumber?: string;
    reportIntervalMin?: number;
  };

  wechat?: {
    enabled: boolean;
    contact?: string;
    condaEnv?: string;
    pythonCommand?: string;
  };
};

export async function runChannels(config: ChannelRunnerConfig): Promise<void> {
  const engine = await MetaClawEngine.create(config.engine);
  const projectRoot = config.engine.projectPath;

  const bots: Array<{ name: string; stop: () => void | Promise<void> }> = [];

  // ── Telegram ────────────────────────────────────────────────────────────────
  if (config.telegram) {
    const tgBot = new MetaClawTelegramBot({
      token: config.telegram.token,
      allowedUserIds: config.telegram.allowedUserIds,
      engine,
    });
    tgBot.start(() => {
      console.log("[Bot] Telegram channel ready.");
    });
    bots.push({ name: "Telegram", stop: () => tgBot.stop() });
  }

  // ── WhatsApp ─────────────────────────────────────────────────────────────────
  if (config.whatsapp?.enabled) {
    const waBot = new MetaClawWhatsAppBot({
      projectRoot,
      allowedNumbers: config.whatsapp.allowedNumbers,
      reportNumber: config.whatsapp.reportNumber,
      reportIntervalMin: config.whatsapp.reportIntervalMin,
      engine,
    });
    waBot.start(() => {
      console.log("[Bot] WhatsApp channel ready.");
    });
    bots.push({ name: "WhatsApp", stop: () => waBot.stop() });
  }

  // ── WeChat ───────────────────────────────────────────────────────────────────
  if (config.wechat?.enabled) {
    const wcBot = new MetaClawWeChatBot({
      projectRoot,
      contact: config.wechat.contact,
      condaEnv: config.wechat.condaEnv,
      pythonCommand: config.wechat.pythonCommand,
      engine,
    });
    wcBot.start((contact) => {
      console.log(`[Bot] WeChat channel ready (listening to: ${contact}).`);
    });
    bots.push({ name: "WeChat", stop: () => wcBot.stop() });
  }

  if (bots.length === 0) {
    console.error(
      "[Bot] No channels configured. Set at least one in .env:\n" +
        "  METACLAW_TELEGRAM_TOKEN=<token>    — Telegram bot\n" +
        "  METACLAW_WHATSAPP=1                — WhatsApp (scan QR on first run)\n" +
        "  METACLAW_WECHAT=1                  — WeChat (requires WeChat desktop)",
    );
    process.exit(1);
  }

  const channelNames = bots.map((b) => b.name).join(", ");
  console.log(`\n[Bot] MetaClaw bot running on: ${channelNames}`);
  console.log("[Bot] Press Ctrl+C to stop.\n");

  // Graceful shutdown
  const shutdown = async (): Promise<void> => {
    console.log("\n[Bot] Shutting down...");
    await Promise.all(bots.map((b) => Promise.resolve(b.stop())));
    process.exit(0);
  };

  process.on("SIGINT", () => void shutdown());
  process.on("SIGTERM", () => void shutdown());

  // Keep process alive
  await new Promise<void>(() => {
    // Never resolves — process stays alive until signal
  });
}
