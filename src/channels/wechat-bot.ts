/**
 * MetaClaw WeChat Bot
 *
 * Bridges between wxauto (Windows WeChat desktop) and MetaClawEngine.
 * Spawns python/simulation/wechat_bot.py as a child process and communicates over stdin/stdout
 * using bounded METACLAW-YAML/1 byte frames.
 *
 * Setup:
 *   1. Run MetaClaw\setup_wechat.bat  (installs wxauto in the metaclawsim conda env)
 *   2. Make sure WeChat desktop is running and logged in on Windows
 *   3. Set METACLAW_WECHAT=1 in .env
 *   4. Optional: METACLAW_WECHAT_CONTACT=Alice  (blank = first session)
 *   5. Run: metaclaw bot --wechat
 */

import { spawn, type ChildProcess } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { encodeYamlFrame, YamlFrameReader } from "../utils/yaml-frame.js";
import type { MetaClawEngine } from "../metaclaw/engine.js";
import { resolveCondaInvocation, resolvePythonRuntime } from "../metaclaw/python-runtime.js";

export type WeChatBotConfig = {
  projectRoot: string;
  condaEnv?: string;
  pythonCommand?: string;
  contact?: string;
  pollIntervalSeconds?: number;
  engine: MetaClawEngine;
};

type WeChatLine =
  | { type: "ready"; contact: string }
  | { type: "message"; sender: string; text: string }
  | { type: "error"; message: string };

export class MetaClawWeChatBot {
  private readonly config: WeChatBotConfig;
  private child: ChildProcess | null = null;

  constructor(config: WeChatBotConfig) {
    this.config = config;
  }

  start(onReady?: (contact: string) => void): void {
    const { projectRoot } = this.config;
    const runtime = resolvePythonRuntime({
      condaEnv: this.config.condaEnv,
      pythonCommand: this.config.pythonCommand,
    });
    const { condaEnv, pythonCommand } = runtime;
    const primaryScriptPath = path.resolve(projectRoot, "python", "simulation", "wechat_bot.py");
    const legacyScriptPath = path.resolve(projectRoot, "Code", "wechat_bot.py");
    const scriptPath = fs.existsSync(primaryScriptPath) ? primaryScriptPath : legacyScriptPath;

    const args = [scriptPath];
    if (this.config.contact) args.push("--contact", this.config.contact);
    if (this.config.pollIntervalSeconds) {
      args.push("--poll-interval", String(this.config.pollIntervalSeconds));
    }

    const conda = condaEnv ? resolveCondaInvocation(pythonCommand) : null;
    const command = conda?.command ?? pythonCommand;
    const spawnArgs = conda
      ? [
          ...conda.prefixArgs,
          "run",
          "-n",
          condaEnv,
          "--no-capture-output",
          pythonCommand,
          ...args,
        ]
      : args;

    this.child = spawn(command, spawnArgs, {
      stdio: ["pipe", "pipe", "pipe"],
      cwd: projectRoot,
      windowsHide: true,
      shell: false,
      env: { ...process.env, PYTHONPATH: [path.resolve(projectRoot, "python"), process.env.PYTHONPATH].filter(Boolean).join(path.delimiter) },
    });

    const child = this.child;

    // Log stderr for debugging
    child.stderr?.on("data", (chunk: Buffer) => {
      const line = chunk.toString("utf8").trim();
      if (line) console.error("[WeChat stderr]", line);
    });

    const frames = new YamlFrameReader((value) => {
      if (!value || typeof value !== "object" || Array.isArray(value)) throw new Error("Invalid WeChat event mapping");
      const record = value as Record<string, unknown>;
      const required = record.type === "ready" ? ["contact"] : record.type === "error" ? ["message"] : record.type === "message" ? ["sender", "text"] : null;
      if (!required || required.some(key => typeof record[key] !== "string")) throw new Error("Invalid WeChat event fields");
      const msg = record as WeChatLine;

      if (msg.type === "ready") {
        console.log(`[WeChat] Bot ready — listening to: ${msg.contact}`);
        onReady?.(msg.contact);
        return;
      }

      if (msg.type === "error") {
        console.error("[WeChat] Error:", msg.message);
        return;
      }

      if (msg.type === "message") {
        void this.handleMessage(msg.sender, msg.text, child);
      }
    });
    child.stdout?.on("data", (chunk: Buffer) => {
      try { frames.push(chunk); }
      catch (error) {
        console.error("[WeChat] Invalid owned IPC stream:", error instanceof Error ? error.message : String(error));
        child.kill();
      }
    });
    child.stdout?.on("end", () => {
      try { frames.finish(); }
      catch (error) { console.error("[WeChat] Incomplete owned IPC stream:", String(error)); }
    });

    child.on("exit", (code) => {
      console.log(`[WeChat] Bot process exited (code ${String(code)})`);
      if (this.child === child) this.child = null;
    });

    child.on("error", (err) => {
      console.error("[WeChat] Failed to start bot process:", err.message);
      console.error("  Make sure wxauto is installed in the metaclawsim environment: run MetaClaw\\setup_wechat.bat");
    });
  }

  private async handleMessage(sender: string, text: string, child: ChildProcess): Promise<void> {
    const trimmed = text.trim();
    if (!trimmed) return;

    console.log(`[WeChat] <- ${sender}: ${trimmed}`);

    // Acknowledge receipt
    this.sendTo(child, sender, `⏳ Processing: "${trimmed}"`);

    const logLines: string[] = [];
    try {
      const result = await this.config.engine.executeInstruction(trimmed, (line) =>
        logLines.push(line),
      );
      const reply = result.lines.join("\n").trim() || "Done.";
      // WeChat has a ~4000 char practical limit per message
      if (reply.length <= 4000) {
        this.sendTo(child, sender, reply);
      } else {
        // Split into multiple messages
        for (let i = 0; i < reply.length; i += 4000) {
          this.sendTo(child, sender, reply.slice(i, i + 4000));
        }
      }
    } catch (err) {
      const errMsg = err instanceof Error ? err.message : String(err);
      console.error("[WeChat] Engine error:", errMsg);
      this.sendTo(child, sender, `Error: ${errMsg}`);
    }
  }

  private sendTo(child: ChildProcess, to: string, text: string): void {
    child.stdin?.write(encodeYamlFrame({ type: "send", to, text }));
    console.log(`[WeChat] -> ${to}: ${text.slice(0, 80)}${text.length > 80 ? "…" : ""}`);
  }

  stop(): void {
    if (this.child) {
      const child = this.child;
      try {
        child.stdin?.write(encodeYamlFrame({ type: "stop" }));
      } catch {
        // ignore
      }
      setTimeout(() => {
        child.kill();
        if (this.child === child) this.child = null;
      }, 1000);
    }
  }
}
