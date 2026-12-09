"""Verify actual Windows x64 suite images and start the archived host on a clean PATH."""
import argparse
from contextlib import contextmanager
import ctypes
from datetime import datetime, timezone
import http.client
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import socket
import struct
import subprocess
import tempfile
import time
import tomllib
import zipfile

HOST = "bin/metaclaw-studio-runtime.exe"
SYSTEM_DLLS = frozenset({
    "advapi32.dll", "bcrypt.dll", "bcryptprimitives.dll", "crypt32.dll", "gdi32.dll", "iphlpapi.dll",
    "kernel32.dll", "kernelbase.dll", "ncrypt.dll", "ntdll.dll", "ole32.dll", "oleaut32.dll", "psapi.dll",
    "rpcrt4.dll", "secur32.dll", "shell32.dll", "user32.dll", "userenv.dll", "ws2_32.dll", "ucrtbase.dll",
})
API_SET = re.compile(r"api-ms-win-(?:core|crt)-[a-z0-9-]+-l[0-9]+-[0-9]+-[0-9]+\.dll")
NATIVE_NOTICES = {"notices/OpenSSL-LICENSE.txt", "notices/libssh2-COPYING.txt", "notices/WINDOWS-NATIVE-LINKAGE.txt"}


def dumpbin_path():
    locator = Path(os.environ["ProgramFiles(x86)"])/"Microsoft Visual Studio/Installer/vswhere.exe"
    query = [str(locator), "-latest", "-products", "*", "-requires", "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
             "-find", "VC/Tools/MSVC/*/bin/Hostx64/x64/dumpbin.exe"]
    lines = subprocess.check_output(query, text=True).splitlines()
    candidates = [Path(line.strip()) for line in lines if line.strip() and Path(line.strip()).is_file()]
    if not candidates:
        raise ValueError("Visual Studio x64 dumpbin unavailable")
    return max(candidates, key=lambda p: tuple(int(s) for s in p.parents[3].name.split(".")))


def inspect_executable(image, dumpbin):
    with image.open("rb") as stream:
        if stream.read(2) != b"MZ":
            raise ValueError(f"{image.name}: expected a Windows PE")
        stream.seek(0x3c)
        offset, = struct.unpack("<I", stream.read(4))
        stream.seek(offset)
        if stream.read(6) != b"PE\x00\x00\x64\x86":
            raise ValueError(f"{image.name}: expected an x64 executable")
    result = subprocess.run([str(dumpbin), "/nologo", "/dependents", str(image)], check=True,
                            capture_output=True, text=True, env={**os.environ, "VSLANG": "1033"}, timeout=30)
    return supported_imports(image.name, result.stdout)


def supported_imports(name, output):
    dependencies = set()
    inside = False
    for line in output.splitlines():
        if line.startswith("  ") and not line.startswith("   "):
            inside = line.strip() in {"Image has the following dependencies:", "Image has the following delay load dependencies:"}
        elif inside and line.strip():
            dependencies.add(line.strip().lower())
    if not dependencies:
        raise ValueError(f"{name}: no native dependencies read from the executable")
    unsupported = sorted(name for name in dependencies if name not in SYSTEM_DLLS and not API_SET.fullmatch(name))
    if unsupported:
        raise ValueError(f"{name}: imports outside the supported Windows system DLLs: {', '.join(unsupported)}")
    return sorted(dependencies)


def start_host(image, work):
    web = work/"web"
    web.mkdir()
    marker = secrets.token_hex(24).encode("ascii")
    (web/"index.html").write_bytes(marker)
    with socket.socket() as reserve:
        reserve.bind(("127.0.0.1", 0))
        port = reserve.getsockname()[1]
    config = work/"loader-config.json"
    config.write_text(json.dumps(dict(port=port, static_root=str(web), jobs_root=str(work/"jobs"),
                                      defer_antenna_start=True, token_env="METACLAW_LOADER_TOKEN")), encoding="utf-8")
    windows = Path(os.environ["SystemRoot"])
    env = {"SystemRoot": str(windows), "WINDIR": str(windows), "PATH": str(windows/"System32"),
           "TEMP": str(work), "TMP": str(work), "LOCALAPPDATA": str(work), "USERPROFILE": str(work),
           "METACLAW_LOADER_TOKEN": secrets.token_hex(40)}
    with (work/"host.log").open("w+b") as log:
        # Windows inherits the launcher's error mode. A missing dependency must
        # return its loader status without opening an interactive OS dialog.
        kernel = ctypes.windll.kernel32
        previous = kernel.GetErrorMode()
        kernel.SetErrorMode(previous | 0x0001 | 0x0002 | 0x8000)
        try:
            owned = subprocess.Popen([str(image), str(config)], cwd=work, env=env, stdout=log,
                                     stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                     creationflags=subprocess.CREATE_NO_WINDOW)
        finally:
            kernel.SetErrorMode(previous)
        with owned as child:
            try:
                deadline = time.monotonic()+25
                while child.poll() is None and time.monotonic() < deadline:
                    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=1)
                    try:
                        connection.request("GET", "/index.html")
                        response = connection.getresponse()
                        if response.status == 200 and response.read(len(marker)+1) == marker:
                            return {"config": "ordinary native Config", "http_status": 200,
                                    "marker_matched": True, "path": "Windows/System32", "worker_deferred": True}
                    except (OSError, http.client.HTTPException):
                        pass
                    finally:
                        connection.close()
                    time.sleep(.1)
                code = child.poll()
                log.seek(0)
                detail = log.read(3000).decode("utf-8", errors="replace")
                raise ValueError(f"shipped host did not serve its own config (exit={code}): {detail}")
            finally:
                if child.poll() is None:
                    child.terminate()
                    child.wait(timeout=10)


@contextmanager
def loader_scratch(parent, attempts=40, delay=.25):
    """A temporary directory whose removal waits for Windows to release an executable that has just exited.

    The wait is bounded and a directory that still cannot be removed fails the check.
    """
    scratch = Path(tempfile.mkdtemp(prefix="windows-loader-", dir=parent))
    try:
        yield scratch
    finally:
        for attempt in range(attempts):
            try:
                shutil.rmtree(scratch)
                break
            except PermissionError:
                if attempt == attempts-1:
                    raise
                time.sleep(delay)


def verify(archive, lock, destination):
    packages = {p["name"]:p["version"] for p in tomllib.loads(lock.read_text(encoding="utf-8"))["package"]}
    tool = dumpbin_path()
    rows = {}
    with loader_scratch(destination.parent) as scratch:
        work = Path(scratch)
        with zipfile.ZipFile(archive) as bundle:
            manifest = json.loads(bundle.read("SUITE_PACKAGE.json"))
            binaries = manifest["executables"]
            names = bundle.namelist()
            if (not isinstance(binaries, list) or HOST not in binaries or len(set(binaries)) != len(binaries)
                    or sorted(binaries) != sorted(n for n in names if n.casefold().startswith("bin/"))):
                raise ValueError("archive binary inventory differs from the suite manifest")
            for name in [HOST, *(n for n in binaries if n != HOST)]:
                info = bundle.getinfo(name)
                if not re.fullmatch(r"bin/metaclaw-[a-z0-9-]+\.exe", name) or not 0 < info.file_size <= 256 << 20:
                    raise ValueError("invalid suite executable member")
                image = work/Path(name).name
                with bundle.open(info) as src, image.open("xb") as dst:
                    shutil.copyfileobj(src, dst)
                rows[name] = dict(bytes=info.file_size, imports=inspect_executable(image, tool))
                if name != HOST:
                    image.unlink()
            if not NATIVE_NOTICES.issubset(names):
                raise ValueError("archive lacks native component distribution notices")
            identity = json.loads(bundle.read("receipts/SOURCE_IDENTITY.json"))
            linkage = identity.get("windows_linkage", {})
            if (identity.get("version") != manifest["version"] or not identity.get("source_commit")
                    or linkage.get("target") != "x86_64-pc-windows-msvc" or linkage.get("crt") != "static"
                    or linkage.get("openssl") != "vendored static via Cargo.lock"
                    or set(linkage.get("licenses", [])) != NATIVE_NOTICES):
                raise ValueError("archive lacks its version-bound Windows binary provenance")
        smoke = start_host(work/Path(HOST).name, work)
    record = dict(schema="metaclaw.windows-suite-loader/1", version=manifest["version"], source_commit=identity["source_commit"],
                  checked_at=datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                  msvc_inspection_tools=tool.parents[3].name,
                  linking=dict(target="x86_64-pc-windows-msvc", crt="static", openssl="vendored static",
                               cargo_lock={name:packages[name] for name in ("ssh2", "libssh2-sys", "openssl-sys", "openssl-src", "libz-sys")}),
                  executable_imports=rows, host=smoke, licenses=sorted(NATIVE_NOTICES))
    destination.write_text(json.dumps(record, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--lock", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if os.name != "nt":
        parser.error("Windows x64 host required")
    verify(args.archive, args.lock, args.output)
