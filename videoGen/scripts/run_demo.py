#!/usr/bin/env python
"""Render one shot of a videoGen project through a local ComfyUI.

Reads projects/<id>/project.yaml, loads the shot's API-format workflow, fills
the placeholders, uploads the reference image, submits to ComfyUI's /prompt,
polls /history until the output exists, pulls the video back through /view,
and writes an immutable take record with everything needed to reproduce it.

Usage:
    python run_demo.py                                   # robot-demo / shot-001
    python run_demo.py --project robot-demo --shot shot-001
    python run_demo.py --start                           # launch ComfyUI if not already up
    python run_demo.py --seed 7 --length 81 --width 832 --height 480   # overrides for quick tests
    python run_demo.py --preflight-only                  # validate graph against /object_info, no run

Outputs:
    videoGen/output/<project>/<take-id>.mp4              (gitignored)
    videoGen/projects/<project>/takes/<take-id>.yaml     (tracked; the record)
"""
from __future__ import annotations

import argparse
import hashlib
import mimetypes
import os
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from datetime import datetime, timezone
from pathlib import Path

from types import SimpleNamespace
import runpy
protocol = SimpleNamespace(**runpy.run_path(str(Path(__file__).resolve().parents[1] / 'service' / 'data_protocol.py')))

HERE = Path(__file__).resolve().parent
VIDEOGEN = HERE.parent
DEFAULT_COMFY_DIR = Path(r"D:\ComfyUI")
DEFAULT_PY = Path(os.environ.get("USERPROFILE", "")) / "anaconda3" / "envs" / "videogen" / "python.exe"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


# ------------------------------------------------------------------ HTTP helpers
def get_json(url: str, timeout: float = 30) -> dict:
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return protocol.external.loads(r.read(protocol.MAX_BYTES + 1), max_bytes=protocol.MAX_BYTES)


def post_json(url: str, payload: dict, timeout: float = 60) -> dict:
    data = protocol.external.dumps(payload, max_bytes=protocol.MAX_BYTES).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return protocol.external.loads(r.read(protocol.MAX_BYTES + 1), max_bytes=protocol.MAX_BYTES)


def upload_image(base: str, path: Path, name: str) -> str:
    boundary = "----videogen" + uuid.uuid4().hex
    ctype = mimetypes.guess_type(str(path))[0] or "application/octet-stream"
    body = b"".join([
        f"--{boundary}\r\n".encode(),
        f'Content-Disposition: form-data; name="image"; filename="{name}"\r\n'.encode(),
        f"Content-Type: {ctype}\r\n\r\n".encode(),
        path.read_bytes(), b"\r\n",
        f"--{boundary}\r\n".encode(),
        b'Content-Disposition: form-data; name="overwrite"\r\n\r\ntrue\r\n',
        f"--{boundary}--\r\n".encode(),
    ])
    req = urllib.request.Request(f"{base}/upload/image", data=body,
                                 headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return protocol.external.loads(r.read(protocol.MAX_BYTES + 1), max_bytes=protocol.MAX_BYTES)["name"]


def fetch_view(base: str, filename: str, subfolder: str, ftype: str) -> bytes:
    q = urllib.parse.urlencode({"filename": filename, "subfolder": subfolder, "type": ftype})
    with urllib.request.urlopen(f"{base}/view?{q}", timeout=600) as r:
        return r.read()


def comfy_up(base: str) -> dict | None:
    try:
        return get_json(f"{base}/system_stats", timeout=5)
    except Exception:  # noqa: BLE001
        return None


# ------------------------------------------------------------------ graph handling
def load_shot(project_id: str, shot_id: str) -> tuple[dict, dict, Path]:
    pdir = VIDEOGEN / "projects" / project_id
    project = protocol.read(pdir / "project.yaml")
    shot = next((s for s in project["shots"] if s["id"] == shot_id), None)
    if shot is None:
        raise SystemExit(f"shot {shot_id} not in {pdir / 'project.yaml'}")
    return project, shot, pdir


def build_graph(shot: dict, pdir: Path, ref_name: str, prefix: str, overrides: dict) -> tuple[dict, dict]:
    wf_path = (pdir / shot["workflow"]).resolve()
    wf = protocol.read(wf_path)
    meta = wf.pop("_meta", {})
    params = {
        "width": shot["width"], "height": shot["height"], "length": shot["length"], "fps": shot["fps"],
        "seed": shot["seed"], "steps": shot["steps"], "cfg": shot["cfg"],
        "sampler": shot["sampler"], "scheduler": shot["scheduler"], "shift": shot["shift"],
    }
    params.update({k: v for k, v in overrides.items() if v is not None})

    def sub(v):
        if isinstance(v, str):
            return (v.replace("__POSITIVE_PROMPT__", shot["prompt"])
                     .replace("__NEGATIVE_PROMPT__", shot["negative_prompt"])
                     .replace("__REFERENCE_IMAGE__", ref_name)
                     .replace("__FILENAME_PREFIX__", prefix))
        return v

    for node in wf.values():
        node.pop("_meta", None)
        node["inputs"] = {k: sub(v) for k, v in node["inputs"].items()}
        ct = node["class_type"]
        if ct == "Wan22ImageToVideoLatent":
            node["inputs"].update(width=params["width"], height=params["height"], length=params["length"])
        elif ct == "KSampler":
            node["inputs"].update(seed=params["seed"], steps=params["steps"], cfg=params["cfg"],
                                  sampler_name=params["sampler"], scheduler=params["scheduler"])
        elif ct == "ModelSamplingSD3":
            node["inputs"]["shift"] = params["shift"]
        elif ct == "CreateVideo":
            node["inputs"]["fps"] = params["fps"]
    return wf, {"workflow_path": str(wf_path.relative_to(VIDEOGEN)), "workflow_meta": meta, "params": params}


def preflight(base: str, graph: dict) -> list[str]:
    """Validate every node against ComfyUI's /object_info. Returns problems."""
    info = get_json(f"{base}/object_info", timeout=120)
    problems = []
    for nid, node in graph.items():
        ct = node["class_type"]
        if ct not in info:
            problems.append(f"node {nid}: class {ct} not registered in this ComfyUI")
            continue
        spec = info[ct].get("input", {})
        required = spec.get("required", {})
        optional = spec.get("optional", {})
        for name in required:
            if name not in node["inputs"]:
                problems.append(f"node {nid} ({ct}): missing required input '{name}'")
        for name in node["inputs"]:
            if name not in required and name not in optional:
                problems.append(f"node {nid} ({ct}): unknown input '{name}' (will be rejected)")
        for name, val in node["inputs"].items():
            spec_entry = required.get(name) or optional.get(name)
            if spec_entry and isinstance(spec_entry[0], list) and isinstance(val, str) and val not in spec_entry[0]:
                problems.append(f"node {nid} ({ct}): '{name}'='{val}' not among available choices "
                                f"(have {len(spec_entry[0])}: e.g. {spec_entry[0][:3]})")
    return problems


def start_comfy(comfy_dir: Path, py: Path, port: int) -> subprocess.Popen:
    if not (comfy_dir / "main.py").exists():
        raise SystemExit(f"ComfyUI not found at {comfy_dir}; run setup_comfyui.ps1 first")
    if not py.exists():
        raise SystemExit(f"python not found at {py}; run setup_comfyui.ps1 first")
    log = VIDEOGEN / "output" / "comfyui-server.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    print(f"starting ComfyUI -> {log}")
    return subprocess.Popen(
        [str(py), "main.py", "--listen", "127.0.0.1", "--port", str(port), "--disable-auto-launch"],
        cwd=str(comfy_dir), stdout=log.open("ab"), stderr=subprocess.STDOUT,
        creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0))


# ------------------------------------------------------------------ main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project", default="robot-demo")
    ap.add_argument("--shot", default="shot-001")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8188)
    ap.add_argument("--start", action="store_true", help="launch ComfyUI if it is not responding")
    ap.add_argument("--comfy-dir", type=Path, default=DEFAULT_COMFY_DIR)
    ap.add_argument("--python", type=Path, default=DEFAULT_PY, help="interpreter used with --start")
    ap.add_argument("--preflight-only", action="store_true")
    ap.add_argument("--timeout", type=int, default=3600, help="seconds to wait for the render")
    for k in ("seed", "steps", "length", "width", "height", "fps"):
        ap.add_argument(f"--{k}", type=int)
    ap.add_argument("--cfg", type=float)
    args = ap.parse_args()

    base = f"http://{args.host}:{args.port}"
    project, shot, pdir = load_shot(args.project, args.shot)
    take_id = f"{shot['id']}-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    out_dir = VIDEOGEN / "output" / project["id"]
    takes_dir = pdir / shot.get("takes_dir", "takes/")
    out_dir.mkdir(parents=True, exist_ok=True)
    takes_dir.mkdir(parents=True, exist_ok=True)

    stats = comfy_up(base)
    proc = None
    if stats is None:
        if not args.start:
            print(f"ComfyUI not responding at {base}; pass --start to launch it", file=sys.stderr)
            return 2
        proc = start_comfy(args.comfy_dir, args.python, args.port)
        t0 = time.time()
        while stats is None and time.time() - t0 < 300:
            time.sleep(3)
            stats = comfy_up(base)
            if proc.poll() is not None:
                print("ComfyUI exited during startup; see output/comfyui-server.log", file=sys.stderr)
                return 2
        if stats is None:
            print("ComfyUI did not come up within 300 s", file=sys.stderr)
            return 2
    dev = stats["devices"][0]
    print(f"ComfyUI {stats['system'].get('comfyui_version', '?')} | torch {stats['system'].get('pytorch_version', '?')} | "
          f"{dev['name']} vram {dev['vram_total'] / 2**30:.1f} GiB free {dev['vram_free'] / 2**30:.1f} GiB")

    ref_path = (pdir / shot["reference_image"]).resolve()
    ref_name = f"{project['id']}-{ref_path.name}"
    overrides = {"seed": args.seed, "steps": args.steps, "length": args.length, "width": args.width,
                 "height": args.height, "fps": args.fps, "cfg": args.cfg}
    graph, ginfo = build_graph(shot, pdir, ref_name, f"video/{project['id']}/{take_id}", overrides)

    # Upload BEFORE preflight: LoadImage's choices are the files in ComfyUI/input,
    # so the reference must be there for the graph to validate.
    uploaded = upload_image(base, ref_path, ref_name)
    print(f"uploaded reference as {uploaded}")
    graph[next(k for k, v in graph.items() if v["class_type"] == "LoadImage")]["inputs"]["image"] = uploaded

    problems = preflight(base, graph)
    if problems:
        print("preflight FAILED:")
        for p in problems:
            print("  -", p)
        return 3
    print(f"preflight OK: {len(graph)} nodes validated against /object_info")
    if args.preflight_only:
        return 0

    client_id = uuid.uuid4().hex
    t_submit = time.time()
    resp = post_json(f"{base}/prompt", {"prompt": graph, "client_id": client_id})
    if "prompt_id" not in resp:
        print("submit rejected:", protocol.yaml.dumps(resp))
        return 3
    pid = resp["prompt_id"]
    p = ginfo["params"]
    print(f"submitted prompt {pid}  {p['width']}x{p['height']} x{p['length']}f @{p['fps']}fps  "
          f"{p['steps']} steps cfg {p['cfg']} seed {p['seed']}")

    outputs = None
    while time.time() - t_submit < args.timeout:
        time.sleep(3)
        hist = get_json(f"{base}/history/{pid}")
        entry = hist.get(pid)
        if entry:
            st = entry.get("status", {})
            if st.get("status_str") == "error":
                print("render ERROR:", protocol.yaml.dumps(st)[:4000])
                return 4
            if entry.get("outputs"):
                outputs = entry["outputs"]
                break
        q = get_json(f"{base}/queue")
        running = len(q.get("queue_running", []))
        print(f"  {time.time() - t_submit:6.0f}s  running={running} pending={len(q.get('queue_pending', []))}", end="\r")
    print()
    if outputs is None:
        print("timed out waiting for the render", file=sys.stderr)
        return 4
    t_done = time.time()

    files = []
    for nid, out in outputs.items():
        for key, items in out.items():
            if isinstance(items, list):
                for it in items:
                    if isinstance(it, dict) and "filename" in it:
                        files.append((nid, key, it))
    videos = [f for f in files if f[2]["filename"].lower().endswith((".mp4", ".webm", ".mkv", ".mov"))]
    if not videos:
        print("no video in outputs:", protocol.yaml.dumps(outputs)[:2000])
        return 4
    nid, key, it = videos[0]
    data = fetch_view(base, it["filename"], it.get("subfolder", ""), it.get("type", "output"))
    out_path = out_dir / f"{take_id}{Path(it['filename']).suffix}"
    out_path.write_bytes(data)
    digest = sha256_of(out_path)

    zoo = protocol.read(VIDEOGEN / "models" / "zoo.yaml")
    model = next((m for m in zoo["models"] if m["id"] == shot["model_zoo_id"]), None)
    record = {
        "schema": "metaclaw.videogen.take/2",
        "take_id": take_id,
        "project": project["id"],
        "shot": shot["id"],
        "kind": shot["kind"],
        "created_at_utc": utc_now(),
        "machine": {"hostname": os.environ.get("COMPUTERNAME", "unknown"), "gpu": dev["name"],
                    "vram_total_bytes": dev["vram_total"], "comfyui_version": stats["system"].get("comfyui_version"),
                    "pytorch_version": stats["system"].get("pytorch_version")},
        "model": {"zoo_id": shot["model_zoo_id"], "repo": model and model["repo"],
                  "revision_sha": model and model["revision_sha"], "license": model and model["license"],
                  "files": model and [f["path"] for f in model["files"]]},
        "reference_image": {"path": str(ref_path.relative_to(VIDEOGEN)), "sha256": sha256_of(ref_path)},
        "prompt": shot["prompt"],
        "negative_prompt": shot["negative_prompt"],
        **ginfo,
        "comfy_prompt_id": pid,
        "timing_s": {"submit_to_done": round(t_done - t_submit, 1)},
        "output": {"path": str(out_path.relative_to(VIDEOGEN)), "bytes": len(data), "sha256": digest,
                   "comfy_node": nid, "comfy_key": key, "comfy_filename": it["filename"]},
        "evidence": "process completion only: the graph executed on the stated hardware and produced a file. No quality, parity, or benchmark claim.",
    }
    rec_path = takes_dir / f"{take_id}.yaml"
    protocol.write_new(rec_path, record)
    print(f"\nDONE in {t_done - t_submit:.0f}s")
    print(f"video : {out_path}")
    print(f"record: {rec_path}")
    if proc is not None:
        print("(ComfyUI left running; stop it from Task Manager or with taskkill when finished)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
