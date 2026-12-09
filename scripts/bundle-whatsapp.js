/** Bundle the WhatsApp helper with the locked userland punycode implementation. */
import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import { buildSync } from "esbuild";

const scriptPath = fileURLToPath(import.meta.url);
const defaultRoot = path.dirname(path.dirname(scriptPath));

function requireRegularFile(filePath, label) {
  let metadata;
  try {
    metadata = fs.lstatSync(filePath);
  } catch (error) {
    throw new Error(`${label} is missing: ${filePath}`, { cause: error });
  }
  if (metadata.isSymbolicLink() || !metadata.isFile() || metadata.size === 0) {
    throw new Error(`${label} must be a non-empty regular non-link file: ${filePath}`);
  }
}

function publishFile(temporary, target) {
  const backup = `${target}.bak-${process.pid}-${crypto.randomUUID()}`;
  let backedUp = false;
  try {
    if (fs.existsSync(target)) {
      fs.renameSync(target, backup);
      backedUp = true;
    }
    fs.renameSync(temporary, target);
    if (backedUp) fs.unlinkSync(backup);
  } catch (error) {
    try {
      if (fs.existsSync(temporary)) fs.unlinkSync(temporary);
      if (backedUp && !fs.existsSync(target)) fs.renameSync(backup, target);
    } catch {
      // Preserve the primary error. A backup remains recoverable if rollback fails.
    }
    throw error;
  }
}

export function bundleWhatsappHelper(options = {}) {
  const root = path.resolve(options.root ?? defaultRoot);
  const source = path.join(root, "python", "simulation", "whatsapp_node_helper.mjs");
  const outFile = path.join(root, "python", "simulation", "whatsapp_helper_bundled.cjs");
  const punycodePath = path.join(root, "node_modules", "punycode", "punycode.js");
  requireRegularFile(source, "WhatsApp helper source");
  requireRegularFile(punycodePath, "Locked userland punycode dependency");

  const temporary = `${outFile}.tmp-${process.pid}-${crypto.randomUUID()}.cjs`;
  try {
    buildSync({
      absWorkingDir: root,
      entryPoints: ["python/simulation/whatsapp_node_helper.mjs"],
      outfile: temporary,
      bundle: true,
      platform: "node",
      target: "node20",
      format: "cjs",
      // LocalAuth never calls unzipper's optional S3-v3 helper. Keeping this
      // import external avoids silently shipping an unrelated cloud client.
      external: ["@aws-sdk/client-s3"],
      logLevel: "info",
    });

    const punycodeSource = fs.readFileSync(punycodePath, "utf8");
    let code = fs.readFileSync(temporary, "utf8");
    const count = (code.match(/require\("punycode"\)/g) || []).length;
    if (count === 0) {
      throw new Error(
        'WhatsApp bundle did not contain the expected require("punycode"); refusing an unverified helper.',
      );
    }
    const inlined =
      `(function() { var module = { exports: {} }; var exports = module.exports; var define; ` +
      `${punycodeSource}; return module.exports; })()`;
    code = code.replaceAll('require("punycode")', inlined);
    if (code.includes('require("punycode")')) {
      throw new Error("WhatsApp bundle still references Node's deprecated built-in punycode module.");
    }
    fs.writeFileSync(temporary, code, "utf8");
    requireRegularFile(temporary, "Staged WhatsApp helper");
    publishFile(temporary, outFile);
    console.log(`Published WhatsApp helper with ${count} locked punycode replacement(s): ${outFile}`);
    return { outFile, replacements: count };
  } finally {
    try {
      if (fs.existsSync(temporary)) fs.unlinkSync(temporary);
    } catch {
      // Best-effort cleanup of an unpublishable staging file.
    }
  }
}

if (process.argv[1] && path.resolve(process.argv[1]) === scriptPath) {
  try {
    if (process.argv.length !== 2) {
      throw new Error("Usage: node scripts/bundle-whatsapp.js");
    }
    bundleWhatsappHelper();
  } catch (error) {
    console.error(error instanceof Error ? error.message : String(error));
    process.exitCode = 1;
  }
}
