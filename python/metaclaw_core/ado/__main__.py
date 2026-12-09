"""No-launch ADO inspection/export commands; live resources remain explicit."""
import argparse
from pathlib import Path

from .persistence import ArtifactStore, decode, encode
from .service import AdoService


def main():
    parser = argparse.ArgumentParser(description="ADO geometry drafts and saved evidence (no solver launch)")
    parser.add_argument("--root", type=Path, required=True, help="Persistent ADO artifact directory")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("status")
    draft = sub.add_parser("create-setup")
    draft.add_argument("request", type=Path)
    replay = sub.add_parser("replay")
    replay.add_argument("entity_id")
    export = sub.add_parser("export")
    export.add_argument("entity_id")
    export.add_argument("destination", type=Path)
    args = parser.parse_args()
    if args.command == "export":
        print(ArtifactStore(args.root).export_directory(args.entity_id, args.destination))
        return
    if args.command == "replay":
        result = ArtifactStore(args.root).replay(args.entity_id)
    else:
        service = AdoService(args.root)
        result = service.status() if args.command == "status" else service.create_setup(decode(args.request.read_text(encoding="utf-8")))
    print(encode(result))


if __name__ == "__main__":
    main()
