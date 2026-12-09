/** Closed installer options shared by the real installation entrypoint and tests. */
export type InstallOptions = {
  directory?: string; cache?: string; torch?: string; reuseDependenciesFrom?: string;
  privateWorkbench?: string; privateWorkbenchPackageId?: string;
  offline: boolean; silent: boolean; noRegister: boolean; noDesktopShortcut: boolean;
};

export function parseInstallOptions(args: string[]): InstallOptions {
  const result: InstallOptions = { offline: false, silent: false, noRegister: false, noDesktopShortcut: false };
  const values = { "--dir": "directory", "--cache": "cache", "--torch": "torch",
    "--reuse-dependencies-from": "reuseDependenciesFrom", "--private-workbench": "privateWorkbench",
    "--private-workbench-package-id": "privateWorkbenchPackageId" } as const;
  const flags = { "--offline": "offline", "--silent": "silent", "--no-register": "noRegister",
    "--no-desktop-shortcut": "noDesktopShortcut" } as const;
  const seen = new Set<string>();
  for (let i = 0; i < args.length; i++) {
    const option = args[i];
    if (seen.has(option)) throw new Error(`Duplicate setup option: ${option}`);
    seen.add(option);
    if (Object.hasOwn(values, option)) {
      const value = args[++i];
      if (!value || value.startsWith("--") || /[\0\r\n]/.test(value)) throw new Error(`Missing or invalid ${option} value`);
      result[values[option as keyof typeof values]] = value;
    } else if (Object.hasOwn(flags, option)) {
      result[flags[option as keyof typeof flags]] = true;
    } else throw new Error(`Unknown setup option: ${option}`);
  }
  if ((result.privateWorkbench === undefined) !== (result.privateWorkbenchPackageId === undefined)) {
    throw new Error("Private workbench archive and package identity must be supplied together");
  }
  if (result.privateWorkbenchPackageId !== undefined && !/^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/.test(result.privateWorkbenchPackageId)) {
    throw new Error("Invalid private workbench package identity");
  }
  return result;
}
