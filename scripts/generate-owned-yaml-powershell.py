"""Project the canonical primitive-only PowerShell writer; never launch scripts."""
from pathlib import Path
import argparse
import runpy

ROOT = Path(__file__).resolve().parents[1]
START = "# BEGIN GENERATED METACLAW YAML DATA WRITER\n"
END = "# END GENERATED METACLAW YAML DATA WRITER\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    writer = runpy.run_path(str(ROOT / "python/metaclaw_core/powershell_yaml.py"))["DATA_DOCUMENT_WRITER"]
    path = ROOT / "scripts/owned-yaml.ps1"
    current = path.read_text(encoding="utf-8")
    start, end = current.index(START), current.index(END) + len(END)
    proposed = current[:start] + START + writer + END + current[end:]
    if args.check:
        if current != proposed:
            raise SystemExit("PowerShell YAML writer projection is stale")
    else:
        path.write_text(proposed, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
