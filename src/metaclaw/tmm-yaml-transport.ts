import { loads } from "../utils/yaml-codec.mjs";

export const TMM_YAML_RESULT_PREFIX = "__METACLAW_TMM_YAML_V1__:";
export const TMM_MAX_RESULT_BYTES = 16 * 1024 * 1024;
const MAX_LOG_BYTES = 16 * 1024;
const utf8 = new TextDecoder("utf-8", { fatal: true });

/** Incremental bounded stdout framing. Logs cannot be interpreted as result data. */
export class TmmYamlResultStream {
  private buffer: Buffer = Buffer.alloc(0);
  private expectedBytes: number | null = null;
  private resultSeen = false;
  private stopped = false;

  constructor(
    private readonly onResult: (value: unknown) => void,
    private readonly onLog: (line: string) => void,
  ) {}

  push(chunk: Buffer): void {
    if (this.stopped) throw new Error("TMM result stream is closed.");
    try {
      if (this.buffer.length + chunk.length > TMM_MAX_RESULT_BYTES + MAX_LOG_BYTES) {
        throw new Error("TMM stdout exceeds the bounded stream limit.");
      }
      this.buffer = Buffer.concat([this.buffer, chunk]);
      while (this.buffer.length) {
        if (this.expectedBytes !== null) {
          if (this.buffer.length < this.expectedBytes) return;
          const bytes = this.buffer.subarray(0, this.expectedBytes);
          this.buffer = this.buffer.subarray(this.expectedBytes);
          this.expectedBytes = null;
          const result = loads(bytes, { maxBytes: TMM_MAX_RESULT_BYTES });
          if (!result || typeof result !== "object" || Array.isArray(result)) {
            throw new Error("TMM result must be one YAML mapping.");
          }
          this.resultSeen = true;
          this.onResult(result);
          continue;
        }
        const newline = this.buffer.indexOf(10);
        if (newline < 0) {
          if (this.buffer.length > MAX_LOG_BYTES) throw new Error("TMM stdout line exceeds its limit.");
          return;
        }
        if (newline > MAX_LOG_BYTES) throw new Error("TMM stdout line exceeds its limit.");
        const line = utf8.decode(this.buffer.subarray(0, newline)).replace(/\r$/, "");
        this.buffer = this.buffer.subarray(newline + 1);
        if (line.startsWith(TMM_YAML_RESULT_PREFIX)) {
          const length = line.slice(TMM_YAML_RESULT_PREFIX.length);
          if (this.resultSeen || !/^[1-9][0-9]{0,7}$/.test(length) || Number(length) > TMM_MAX_RESULT_BYTES) {
            throw new Error("TMM result header is invalid, repeated, or oversized.");
          }
          this.expectedBytes = Number(length);
        } else if (line.startsWith("__METACLAW_TMM_")) {
          throw new Error("TMM result protocol is unsupported.");
        } else if (line) this.onLog(line);
      }
    } catch (error) {
      this.stopped = true;
      throw error;
    }
  }

  finish(): void {
    if (this.stopped) throw new Error("TMM result stream is closed.");
    this.stopped = true;
    if (this.expectedBytes !== null) throw new Error("TMM result frame was truncated.");
    if (this.buffer.length) {
      const line = utf8.decode(this.buffer);
      if (line.startsWith("__METACLAW_TMM_")) throw new Error("TMM result header was truncated.");
      this.onLog(line);
    }
    if (!this.resultSeen) throw new Error("TMM runner finished without returning a result payload.");
  }
}
