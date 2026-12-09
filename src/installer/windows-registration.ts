import path from "node:path";
import { createHash } from "node:crypto";
import { spawnSync } from "node:child_process";

export function windowsUninstallKey(installDirectory: string): string {
  const normalized = path.resolve(installDirectory).replace(/[\\/]+$/, "").toLowerCase();
  return `MetaClaw-${createHash("sha256").update(normalized, "utf8").digest("hex").slice(0, 16)}`;
}

/** Per-user registration, with a distinct key for every installed directory. */
export function registerWindowsInstallation(installDirectory: string, version: string): void {
  if (process.platform !== "win32") return;
  const directory = path.resolve(installDirectory);
  const quote = (s: string): string => `'${s.replaceAll("'", "''")}'`;
  const uninstaller = path.join(directory, "metaclaw-uninstall.exe");
  const script = [
    "$ErrorActionPreference = 'Stop'",
    `$key = ${quote(`HKCU:\\Software\\Microsoft\\Windows\\CurrentVersion\\Uninstall\\${windowsUninstallKey(directory)}`)}`,
    "New-Item -Path $key -Force | Out-Null",
    ...Object.entries({ DisplayName: "MetaClaw", DisplayVersion: version, Publisher: "MetaClaw",
      InstallLocation: directory, DisplayIcon: path.join(directory, "metaclaw.exe"),
      UninstallString: `"${uninstaller}" --dir "${directory}" --exact-target-only`,
      QuietUninstallString: `"${uninstaller}" --dir "${directory}" --exact-target-only`,
    }).map(([name, value]) => `New-ItemProperty -LiteralPath $key -Name ${quote(name)} -Value ${quote(value)} -PropertyType String -Force | Out-Null`),
    "New-ItemProperty -LiteralPath $key -Name NoModify -Value 1 -PropertyType DWord -Force | Out-Null",
    "New-ItemProperty -LiteralPath $key -Name NoRepair -Value 1 -PropertyType DWord -Force | Out-Null",
  ].join("\n");
  const result = spawnSync("powershell.exe", ["-NoProfile", "-NonInteractive", "-EncodedCommand", Buffer.from(script, "utf16le").toString("base64")],
    { timeout: 30_000, windowsHide: true, encoding: "utf8" });
  if (result.error || result.status !== 0) throw new Error(`Could not register MetaClaw in Installed apps: ${result.error?.message || result.stderr}`);
}
