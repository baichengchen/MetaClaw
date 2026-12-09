import { dumps, loads } from "./yaml-codec.mjs";

export const YAML_FRAME_MAX_BYTES = 1_048_576;
const HEADER = "METACLAW-YAML/1 ";
const HEADER_MAX_BYTES = 64;

export function encodeYamlFrame(value) {
  const body = Buffer.from(dumps(value, { maxBytes: YAML_FRAME_MAX_BYTES, maxDepth: 24 }), "utf8");
  return Buffer.concat([Buffer.from(`${HEADER}${body.length}\n`, "ascii"), body]);
}

/** Strict incremental framing for owned child-process IPC; stdout is data only. */
export class YamlFrameReader {
  buffer = Buffer.alloc(0);
  expected = null;
  closed = false;

  constructor(onDocument) { this.onDocument = onDocument; }

  push(chunk) {
    if (this.closed) throw new Error("YAML frame stream is closed");
    try {
      // Pipe chunks may contain several frames. Consume incrementally so only
      // the current bounded header/body is retained.
      let offset = 0;
      while (offset < chunk.length) {
        const limit = this.expected ?? HEADER_MAX_BYTES;
        const take = Math.min(limit - this.buffer.length, chunk.length - offset);
        this.buffer = Buffer.concat([this.buffer, chunk.subarray(offset, offset + take)]);
        offset += take;
        if (this.expected === null) {
          const newline = this.buffer.indexOf(10);
          if (newline < 0) {
            if (this.buffer.length === HEADER_MAX_BYTES) throw new Error("YAML frame header exceeds limit");
            continue;
          }
          const header = this.buffer.subarray(0, newline).toString("ascii");
          // Reject non-ASCII bytes instead of accepting lossy ASCII decoding.
          if (!this.buffer.subarray(0, newline).equals(Buffer.from(header, "ascii"))) throw new Error("Invalid YAML frame header");
          const match = /^METACLAW-YAML\/1 ([1-9][0-9]{0,6})$/.exec(header);
          if (!match || Number(match[1]) > YAML_FRAME_MAX_BYTES) throw new Error("Invalid YAML frame header");
          this.expected = Number(match[1]);
          const remainder = this.buffer.subarray(newline + 1);
          this.buffer = Buffer.alloc(0);
          // The bounded header read may have consumed part of a short body or
          // a subsequent frame. Reconsume those bytes under the correct state.
          if (remainder.length) this.push(remainder);
        } else if (this.buffer.length === this.expected) {
          const body = this.buffer;
          this.buffer = Buffer.alloc(0);
          this.expected = null;
          this.onDocument(loads(body, { maxBytes: YAML_FRAME_MAX_BYTES, maxDepth: 24 }));
        }
      }
    } catch (error) { this.closed = true; throw error; }
  }

  finish() {
    if (this.closed) return;
    this.closed = true;
    if (this.expected !== null || this.buffer.length) throw new Error("Truncated YAML frame");
  }
}
