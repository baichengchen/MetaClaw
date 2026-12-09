/** File digest and atomic YAML publication helpers for the online installer signing record. */
import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { dumps } from "../src/utils/yaml-codec.mjs";

export function sha256File(filePath) {
  const metadata = fs.lstatSync(filePath);
  if (metadata.isSymbolicLink() || !metadata.isFile()) {
    throw new Error(`Release input must be a regular non-link file: ${filePath}`);
  }
  const digest = crypto.createHash("sha256");
  const descriptor = fs.openSync(filePath, "r");
  const buffer = Buffer.allocUnsafe(1024 * 1024);
  try {
    let bytesRead;
    do {
      bytesRead = fs.readSync(descriptor, buffer, 0, buffer.length, null);
      if (bytesRead > 0) digest.update(buffer.subarray(0, bytesRead));
    } while (bytesRead > 0);
  } finally {
    fs.closeSync(descriptor);
  }
  return digest.digest("hex");
}

export function atomicWriteYaml(target, document) {
  if (!/\.ya?ml$/i.test(target)) throw new Error("Owned release metadata requires a YAML path");
  const resolved = path.resolve(target);
  fs.mkdirSync(path.dirname(resolved), { recursive: true });
  const nonce = `${process.pid}-${crypto.randomUUID()}`;
  const temporary = `${resolved}.tmp-${nonce}`;
  const backup = `${resolved}.bak-${nonce}`;
  const body = dumps(document);
  fs.writeFileSync(temporary, body, { encoding: "utf8", flag: "wx" });
  let backedUp = false;
  try {
    if (fs.existsSync(resolved)) {
      fs.renameSync(resolved, backup);
      backedUp = true;
    }
    fs.renameSync(temporary, resolved);
    if (backedUp) fs.unlinkSync(backup);
  } catch (error) {
    try {
      if (fs.existsSync(temporary)) fs.unlinkSync(temporary);
      if (backedUp && !fs.existsSync(resolved)) fs.renameSync(backup, resolved);
    } catch {
      // Preserve the primary publish error; backup remains recoverable.
    }
    throw error;
  }
}

// Compatibility spelling; only current YAML destinations are accepted.
export const atomicWriteJson = atomicWriteYaml;
