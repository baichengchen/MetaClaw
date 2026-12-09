import fs from "node:fs";
import path from "node:path";
import { createHash, randomUUID } from "node:crypto";

export type DownloadPin = { url: string; sha256: string; maxBytes: number };
export function hashFile(file: string): string {
  const hash = createHash("sha256");
  const fd = fs.openSync(file, "r");
  try {
    const buffer = Buffer.alloc(1024 * 1024);
    let bytes: number;
    while ((bytes = fs.readSync(fd, buffer, 0, buffer.length, null))) hash.update(buffer.subarray(0, bytes));
  } finally { fs.closeSync(fd); }
  return hash.digest("hex");
}
export function plainTree(target: string): void {
  for (let p = path.resolve(target);; p = path.dirname(p)) {
    if (fs.existsSync(p)) {
      const stat = fs.lstatSync(p);
      if (stat.isSymbolicLink() || !stat.isDirectory()) throw new Error(`Linked or non-directory installation path: ${p}`);
    }
    if (p === path.dirname(p)) break;
  }
}
/** Public HTTPS downloads are size bounded and hash verified before execution. */
export async function download(pin: DownloadPin, directory: string, options: { offline?: boolean } = {}): Promise<string> {
  if (options.offline !== undefined && typeof options.offline !== "boolean") throw new Error("Invalid offline download policy");
  const url = new URL(pin.url);
  if (url.protocol !== "https:" || url.username || url.password || !/^[a-f0-9]{64}$/.test(pin.sha256)) throw new Error("Invalid download pin");
  if (!Number.isSafeInteger(pin.maxBytes) || pin.maxBytes <= 0 || pin.maxBytes > 100_000_000) throw new Error("Invalid download size bound");
  plainTree(directory);
  const target = path.join(directory, pin.sha256);
  if (fs.existsSync(target)) {
    const stat = fs.lstatSync(target);
    if (stat.isSymbolicLink() || !stat.isFile() || stat.size > pin.maxBytes || hashFile(target) !== pin.sha256) throw new Error("Cached download failed integrity");
    return target;
  }
  // Offline means no network attempt, including a fallback after a cache miss.
  if (options.offline) throw new Error("Offline installation requires the pinned runtime in the existing download cache");
  fs.mkdirSync(directory, { recursive: true });
  const temporary = path.join(directory, `.download-${randomUUID()}`);
  const fd = fs.openSync(temporary, "wx");
  try {
    const response = await fetch(pin.url, { redirect: "error", signal: AbortSignal.timeout(300_000) });
    if (!response.ok || !response.body) throw new Error(`Download failed: HTTP ${response.status}`);
    const declared = response.headers.get("content-length");
    if (declared && Number(declared) > pin.maxBytes) throw new Error("Download exceeds size bound");
    let total = 0;
    for await (const chunk of response.body as unknown as AsyncIterable<Uint8Array>) {
      total += chunk.length;
      if (total > pin.maxBytes) throw new Error("Download exceeds size bound");
      fs.writeFileSync(fd, chunk);
    }
    fs.closeSync(fd);
    if (!total || hashFile(temporary) !== pin.sha256) throw new Error("Download failed SHA-256 verification");
    fs.renameSync(temporary, target);
    return target;
  } finally {
    try { fs.closeSync(fd); } catch { /* already closed */ }
    if (fs.existsSync(temporary)) fs.unlinkSync(temporary);
  }
}
