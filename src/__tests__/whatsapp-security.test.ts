import { describe, expect, it } from "vitest";
import { createRequire } from "node:module";
import fs from "node:fs";
import path from "node:path";

const require = createRequire(import.meta.url);

function versionAtLeast(actual: string, minimum: string): boolean {
  const left = actual.split(".").map((part) => Number.parseInt(part, 10));
  const right = minimum.split(".").map((part) => Number.parseInt(part, 10));
  if (
    left.length !== 3 ||
    right.length !== 3 ||
    [...left, ...right].some((part) => !Number.isSafeInteger(part) || part < 0)
  ) {
    return false;
  }
  for (let index = 0; index < 3; index += 1) {
    if (left[index] !== right[index]) return left[index] > right[index];
  }
  return true;
}

describe("WhatsApp Chromium launch policy", () => {
  it("keeps Chromium sandbox and multi-process isolation enabled", () => {
    const source = fs.readFileSync(
      path.resolve("src/channels/whatsapp-bot.ts"),
      "utf8",
    );
    for (const unsafeFlag of [
      "--no-sandbox",
      "--disable-setuid-sandbox",
      "--no-zygote",
      "--single-process",
    ]) {
      expect(source).not.toContain(unsafeFlag);
    }
  });

  it("bundles LocalAuth without a shell or the optional S3 client", () => {
    const bundler = fs.readFileSync(
      path.resolve("scripts/bundle-whatsapp.js"),
      "utf8",
    );
    const helper = fs.readFileSync(
      path.resolve("python/simulation/whatsapp_node_helper.mjs"),
      "utf8",
    );
    const onlineBuilder = fs.readFileSync(
      path.resolve("scripts/package-online-installer.mjs"),
      "utf8",
    );

    expect(bundler).toContain('external: ["@aws-sdk/client-s3"]');
    expect(bundler).toContain("buildSync({");
    expect(bundler).not.toContain("execSync(");
    expect(onlineBuilder).toContain("external: ['@aws-sdk/client-s3']");
    expect(helper).toContain("LocalAuth");
    expect(helper).not.toContain("RemoteAuth");
  });

  it("keeps the audited Puppeteer override and no-launch API surface aligned", () => {
    const packageJson = JSON.parse(
      fs.readFileSync(path.resolve("package.json"), "utf8"),
    ) as {
      engines: { node: string };
      overrides: { "whatsapp-web.js": { puppeteer: string } };
    };
    const lock = JSON.parse(
      fs.readFileSync(path.resolve("package-lock.json"), "utf8"),
    ) as {
      packages: Record<
        string,
        {
          dependencies?: Record<string, string>;
          engines?: { node?: string };
          version?: string;
        }
      >;
    };
    const override = packageJson.overrides["whatsapp-web.js"].puppeteer;
    const puppeteerLock = lock.packages["node_modules/puppeteer"];
    const coreLock = lock.packages["node_modules/puppeteer-core"];
    const browsersLock = lock.packages["node_modules/@puppeteer/browsers"];

    expect(override).toBe("25.0.2");
    expect(puppeteerLock.version).toBe(override);
    expect(coreLock.version).toBe(override);
    expect(puppeteerLock.dependencies?.["puppeteer-core"]).toBe(override);
    expect(puppeteerLock.dependencies?.["@puppeteer/browsers"]).toBe("3.0.2");
    expect(browsersLock.version).toBe("3.0.2");
    expect(browsersLock.engines?.node).toBe(packageJson.engines.node);
    expect(lock.packages["node_modules/extract-zip"]).toBeUndefined();
    expect(versionAtLeast(lock.packages["node_modules/brace-expansion"].version ?? "", "5.0.9")).toBe(true);
    expect(versionAtLeast(lock.packages["node_modules/js-yaml"].version ?? "", "4.3.2")).toBe(true);
    expect(versionAtLeast(lock.packages["node_modules/nanoid"].version ?? "", "3.3.18")).toBe(true);

    const upstream = require("whatsapp-web.js/package.json") as {
      dependencies: { puppeteer: string };
      version: string;
    };
    const puppeteer = require("puppeteer") as {
      connect?: unknown;
      launch?: unknown;
    };
    const wwjs = require("whatsapp-web.js") as {
      Client: new (options: object) => {
        initialize?: unknown;
        options: { puppeteer: { headless: boolean } };
        pupBrowser: unknown;
        sendMessage?: unknown;
      };
      LocalAuth: new () => object;
    };
    const client = new wwjs.Client({
      authStrategy: new wwjs.LocalAuth(),
      puppeteer: { headless: true, args: ["--disable-dev-shm-usage"] },
    });

    // whatsapp-web.js still pins the vulnerable 24.x line upstream. The root
    // override is deliberate until upstream adopts a patched Puppeteer.
    expect(upstream.version).toBe("1.34.7");
    expect(upstream.dependencies.puppeteer).toBe("24.38.0");
    expect(typeof puppeteer.launch).toBe("function");
    expect(typeof puppeteer.connect).toBe("function");
    expect(typeof client.initialize).toBe("function");
    expect(typeof client.sendMessage).toBe("function");
    expect(client.options.puppeteer.headless).toBe(true);
    expect(client.pupBrowser).toBeNull();
  }, 30_000);
});
