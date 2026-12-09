/** File hashing and linked-path guards for the installer's private Python tree. Never installs into a user's Python/Conda. */
import fs from "node:fs";
import path from "node:path";
import { createHash } from "node:crypto";

export function fileSha256(file: string): string {
  const st = fs.lstatSync(file);
  if (!st.isFile() || st.isSymbolicLink()) throw new Error("Payload input is not a regular file.");
  const hash = createHash("sha256");
  const fd = fs.openSync(file, "r");
  const buffer = Buffer.allocUnsafe(1024 * 1024);
  try {
    let n;
    while ((n = fs.readSync(fd, buffer, 0, buffer.length, null))) hash.update(buffer.subarray(0, n));
  } finally { fs.closeSync(fd); }
  return hash.digest("hex");
}

export function plainDirectoryTree(directory: string): void {
  let current = path.resolve(directory);
  for (;;) {
    if (fs.existsSync(current)) {
      const st = fs.lstatSync(current);
      if (!st.isDirectory() || st.isSymbolicLink()) throw new Error(`Refusing linked/non-directory runtime path: ${current}`);
    }
    const parent = path.dirname(current);
    if (parent === current) return;
    current = parent;
  }
}

