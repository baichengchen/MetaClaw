/**
 * MetaClaw Telegram Bot
 *
 * Lets you control MetaClaw from your phone via Telegram:
 *   "simulate millimirror"         -> runs HFSS and replies with CSV path
 *   "fabricate millimirror"        -> simulate + export fabrication artifact
 *   "list skills"                  -> shows available skills
 *   "status"                       -> shows server state
 *   "ask what is a metasurface?"   -> LLM answer (if provider configured)
 *   Any other text                 -> routed through MetaClawEngine normally
 *
 * Setup:
 *   1. Message @BotFather on Telegram -> /newbot -> get token
 *   2. Set METACLAW_TELEGRAM_TOKEN=<token> in .env
 *   3. Optional: set METACLAW_TELEGRAM_ALLOWED_USERS=123456,789012 to restrict access
 *   4. Run: metaclaw bot --telegram
 */

import { Telegraf } from "telegraf";
import type { MetaClawEngine } from "../metaclaw/engine.js";

const MAX_MESSAGE_LENGTH = 3900;

export type TelegramBotConfig = {
  token: string;
  allowedUserIds?: number[];
  engine: MetaClawEngine;
};

function chunkText(text: string, maxLen = MAX_MESSAGE_LENGTH): string[] {
  if (text.length <= maxLen) return [text];
  const chunks: string[] = [];
  for (let i = 0; i < text.length; i += maxLen) {
    chunks.push(text.slice(i, i + maxLen));
  }
  return chunks;
}

async function sendChunked(
  bot: Telegraf,
  chatId: number,
  text: string,
): Promise<void> {
  for (const chunk of chunkText(text)) {
    await bot.telegram.sendMessage(chatId, chunk);
  }
}

export class MetaClawTelegramBot {
  private readonly bot: Telegraf;
  private readonly engine: MetaClawEngine;
  private readonly allowedUsers: Set<number>;

  constructor(config: TelegramBotConfig) {
    this.bot = new Telegraf(config.token);
    this.engine = config.engine;
    this.allowedUsers = new Set(config.allowedUserIds ?? []);
  }

  start(onReady?: () => void): void {
    const bot = this.bot;

    bot.start(async (ctx) => {
      await ctx.reply(
        [
          "MetaClaw Bot - MetaClaw remote control",
          "",
          "Commands:",
          "  simulate millimirror - Run HFSS simulation",
          "  fabricate millimirror - Export the fabrication model",
          "  simulate millimirror frequency_ghz=77 - Override params",
          "  list skills - Show all available skills",
          "  status - MetaClaw and HFSS server state",
          "  ask <question> - Ask the LLM assistant",
          "  help - Show this message",
          "",
          "Simulations can take several minutes. MetaClaw will send progress updates as they arrive.",
        ].join("\n"),
      );
    });

    bot.help(async (ctx) => {
      await ctx.reply(
        [
          "MetaClaw Bot - MetaClaw remote control",
          "",
          "Commands:",
          "  simulate millimirror",
          "  fabricate millimirror",
          "  list skills",
          "  status",
          "  ask <question>",
          "  help",
        ].join("\n"),
      );
    });

    bot.on("text", async (ctx) => {
      const chatId = ctx.chat.id;
      const userId = ctx.from?.id;
      const text = ctx.message.text.trim();

      if (this.allowedUsers.size > 0 && userId !== undefined && !this.allowedUsers.has(userId)) {
        await ctx.reply(
          [
            "Unauthorized.",
            `Your Telegram user ID is: ${userId}`,
            "Ask the lab admin to add you to METACLAW_TELEGRAM_ALLOWED_USERS.",
          ].join("\n"),
        );
        return;
      }

      if (!text || text === "/start" || text === "/help") {
        return;
      }

      const ack = await ctx.reply(`Processing: ${text}`);
      const ackMessageId = ack.message_id;

      const logLines: string[] = [];
      let lastUpdateSent = Date.now();
      let progressMessageId: number | null = null;

      const flushProgress = async (): Promise<void> => {
        if (logLines.length === 0) return;
        const preview = logLines.slice(-10).join("\n");
        try {
          if (progressMessageId) {
            await bot.telegram.editMessageText(
              chatId,
              progressMessageId,
              undefined,
              `Progress:\n${preview}`,
            );
          } else {
            const sent = await bot.telegram.sendMessage(
              chatId,
              `Progress:\n${preview}`,
              {
                reply_parameters: {
                  message_id: ackMessageId,
                },
              },
            );
            progressMessageId = sent.message_id;
          }
        } catch {
          // Ignore message-edit conflicts or no-op edits.
        }
        lastUpdateSent = Date.now();
      };

      const logCollector = (line: string): void => {
        logLines.push(line);
        if (Date.now() - lastUpdateSent > 8_000) {
          void flushProgress();
        }
      };

      try {
        const result = await this.engine.executeInstruction(text, logCollector);
        const replyText = result.lines.join("\n").trim() || "Done.";

        if (progressMessageId) {
          try {
            await bot.telegram.editMessageText(
              chatId,
              progressMessageId,
              undefined,
              `Result:\n${replyText}`,
            );
            return;
          } catch {
            // Fall through to chunked send if the edit fails.
          }
        }

        await sendChunked(bot, chatId, replyText);
      } catch (err) {
        const errText = err instanceof Error ? err.message : String(err);
        await ctx.reply(`Error:\n${errText}`);
      }
    });

    bot.catch((err) => {
      const message = err instanceof Error ? err.message : String(err);
      console.error("[Telegram] Error:", message);
    });

    void bot.launch().then(() => onReady?.()).catch((err) => {
      const message = err instanceof Error ? err.message : String(err);
      console.error("[Telegram] Launch error:", message);
    });
  }

  async stop(): Promise<void> {
    await this.bot.stop();
  }
}
