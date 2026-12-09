"""Build and install the USD BRep <-> OpenCASCADE converters used for STEP.

`usd_to_occt.exe` and `occt_to_usd.exe` are not in the usd-brep wheel or release archive;
they come from a source build.  This script

  1. clones usd-brep at the pinned tag into --work (skipped when the checkout exists),
  2. selects the installed Visual Studio toolset in its repo.toml,
  3. runs prebuild.bat and `repo.bat build -r` with the Packman cache kept inside --work,
  4. copies the two executables, the DLLs they load, the OpenUSD plugin resources and the
     omniSolid schema into --install (default .metaclaw/tools/usd-brep).

    python scripts/build_usd_brep_converters.py
    python scripts/build_usd_brep_converters.py --install-only   # reuse an existing build

`metaclaw_core.geometry.step` finds the folder by default, or through
METACLAW_USD_BREP_TOOLS.  Windows only.  Needs Git, Visual Studio 2019 or 2022 with the
C++ toolset, and about 4 GB of disk for the build.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TAG = "v1.0.1"
REPOSITORY = "https://github.com/NVIDIA-Omniverse/usd-brep.git"
TOOLS = ("usd_to_occt.exe", "occt_to_usd.exe")


def run(command, cwd, env=None) -> None:
    print("+", " ".join(map(str, command)), flush=True)
    subprocess.run(command, cwd=cwd, env=env, check=True)


def visual_studio_version() -> str:
    base = Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / "Microsoft Visual Studio"
    modern = Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Microsoft Visual Studio"
    if any((root / "2019").is_dir() for root in (base, modern)):
        return "vs2019"
    if any((root / "2022").is_dir() for root in (base, modern)):
        return "vs2022"
    raise SystemExit("Visual Studio 2019 or 2022 with the C++ toolset is required")


def build(work: Path) -> Path:
    checkout = work / "usd-brep-src"
    if not (checkout / "repo.toml").is_file():
        work.mkdir(parents=True, exist_ok=True)
        run(["git", "clone", "--depth", "1", "--branch", TAG, REPOSITORY, str(checkout)], cwd=work)
    config = checkout / "repo.toml"
    text = config.read_text(encoding="utf-8")
    wanted = f'msbuild.vs_version = "{visual_studio_version()}"'
    lines = [wanted + line[line.index("  #"):] if line.startswith("msbuild.vs_version") and "  #" in line
             else (wanted if line.startswith("msbuild.vs_version") else line) for line in text.splitlines()]
    config.write_text("\n".join(lines) + "\n", encoding="utf-8")
    env = {**os.environ, "PM_PACKAGES_ROOT": str(work / "packman-cache")}
    run(["cmd", "/c", "prebuild.bat"], cwd=checkout, env=env)
    run(["cmd", "/c", "repo.bat", "build", "-r"], cwd=checkout, env=env)
    return checkout


def install(checkout: Path, target: Path) -> None:
    build_dir = checkout / "_build"
    release = build_dir / "windows-x86_64" / "release"
    usd = build_dir / "target-deps" / "usd" / "release"
    for tool in TOOLS:
        if not (release / tool).is_file():
            raise SystemExit(f"{release / tool} is missing; run without --install-only")
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True)
    for tool in TOOLS:
        shutil.copy2(release / tool, target / tool)
    for folder in (release, usd / "lib", usd / "bin", build_dir / "target-deps" / "python"):
        for dll in folder.glob("*.dll"):
            if not (target / dll.name).exists():
                shutil.copy2(dll, target / dll.name)
    if (usd / "lib" / "usd").is_dir():  # OpenUSD plugin resources, found beside the DLLs
        shutil.copytree(usd / "lib" / "usd", target / "usd")
    shutil.copytree(build_dir / "schema" / "omniSolid" / "resources", target / "omniSolid" / "resources")
    for name in ("LICENSE", "THIRD_PARTY_NOTICES.md"):
        if (checkout / name).is_file():
            shutil.copy2(checkout / name, target / name)
    size = sum(f.stat().st_size for f in target.rglob("*") if f.is_file())
    print(f"installed {len(list(target.rglob('*')))} entries, {size / 1e6:.0f} MB, in {target}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--work", type=Path, default=ROOT / "tmp" / "usd-brep-build")
    parser.add_argument("--install", type=Path, default=ROOT / ".metaclaw" / "tools" / "usd-brep")
    parser.add_argument("--install-only", action="store_true")
    args = parser.parse_args()
    if sys.platform != "win32":
        raise SystemExit("this build script supports Windows only")
    checkout = args.work / "usd-brep-src"
    if not args.install_only:
        checkout = build(args.work)
    install(checkout, args.install)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
