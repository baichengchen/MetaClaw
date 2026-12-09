import fs from "node:fs";
import { ownedMetadataExists, ownedMetadataPath, readOwnedMetadata } from "../owned-metadata.js";
import path from "node:path";
import { randomUUID } from "node:crypto";
import { plainTree } from "./download.js";
import { SUITE_SLOT } from "./suite.js";
import { preserveUnchangedSuiteExecutableIdentity } from "./executable-identity.js";

const owned = new Set(["python", "python-runtime", "node", "application", "imgs", "papers", "metaclaw.exe",
  "metaclaw-core.exe", "metaclaw-runtime.exe", "metaclaw-uninstall.exe", "metaclaw-uninstall.exe.config",
  "metaclaw.ico", "version.yaml", "version.json", ".env"]);

/** Promote prepared files while preserving user data and retaining a rollback copy. */
export function promoteInstallation(stage: string, destination: string): string | null {
  stage = path.resolve(stage); destination = path.resolve(destination);
  plainTree(stage); plainTree(destination);
  if (path.dirname(stage) !== path.dirname(destination) || !path.basename(stage).startsWith(".metaclaw-online-")) throw new Error("Unsafe installation promotion");
  const preparedMarker = ownedMetadataPath(stage, "version");
  if (!ownedMetadataExists(preparedMarker) || readOwnedMetadata(preparedMarker).schema !== "metaclaw.installation.v2") throw new Error("Prepared installation lacks valid metadata");
  if (!fs.existsSync(destination)) { fs.renameSync(stage, destination); return null; }
  if (!fs.readdirSync(destination).length) { fs.rmdirSync(destination); fs.renameSync(stage, destination); return null; }
  const marker = ownedMetadataPath(destination, "version");
  if (!ownedMetadataExists(marker) || fs.lstatSync(marker).isSymbolicLink() || fs.statSync(marker).size > 65536) throw new Error("Destination is not an installed MetaClaw runtime");
  const identity = readOwnedMetadata(marker);
  if (identity.schema !== "metaclaw.installation.v2" || !fs.existsSync(path.join(destination, "metaclaw.exe"))) throw new Error("Destination is not an installed MetaClaw runtime");
  const backup = path.join(path.dirname(destination), `.metaclaw-previous-${randomUUID()}`);
  const preserved: string[] = [];
  // A newly staged suite replaces the previous slot as a whole (kept in the
  // backup); without one, an installed slot is preserved like other content.
  const stagedSuite = fs.existsSync(path.join(stage, SUITE_SLOT));
  // Merge package/user containers such as skills/ without replacing custom
  // skills. Runtime-owned roots are replaced as a whole to remove stale code.
  function collect(relative = ""): void {
    for (const name of fs.readdirSync(path.join(destination, relative))) {
      if (!relative && (owned.has(name.toLowerCase()) || (stagedSuite && name.toLowerCase() === SUITE_SLOT))) continue;
      const rel = path.join(relative, name), prior = path.join(destination, rel), proposed = path.join(stage, rel);
      const stat = fs.lstatSync(prior);
      if (stat.isSymbolicLink()) throw new Error("Linked user data prevents installation promotion");
      if (!fs.existsSync(proposed) || rel === ".metaclaw") { preserved.push(rel); continue; }
      if (stat.isDirectory() && fs.statSync(proposed).isDirectory()) collect(rel);
      // The new package owns coincident files; their predecessors stay in backup.
    }
  }
  collect();
  preserveUnchangedSuiteExecutableIdentity(stage, destination);
  fs.renameSync(destination, backup); // A running/locked destination fails here, before promotion.
  const moved: string[] = [];
  try {
    for (const name of preserved) {
      const proposed = path.join(stage, name);
      if (fs.existsSync(proposed)) {
        // This is newly generated health-check state inside our validated stage.
        // Retain it with the old application rather than replacing user state.
        fs.renameSync(proposed, path.join(backup, `.installation-check-${randomUUID()}`));
      }
      fs.renameSync(path.join(backup, name), proposed); moved.push(name);
    }
    fs.renameSync(stage, destination);
    return backup;
  } catch (error) {
    for (const name of moved.reverse()) fs.renameSync(path.join(stage, name), path.join(backup, name));
    fs.renameSync(backup, destination);
    throw error;
  }
}
