"""Read-only, fail-closed Windows Firewall audit for an AEDT listener.

The helper never changes policy.  It reads the effective ``netsh advfirewall``
view, requires every profile to be enabled with default inbound blocking, and
rejects any enabled inbound Allow rule that can apply to an exact executable
(or, when ports are supplied, an unscoped program/service on those TCP ports).
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
from metaclaw_core import yaml_io
import os
from pathlib import Path
import re
import stat
import subprocess
from typing import Any, Mapping, Sequence


SCHEMA = "metaclaw.hfss_firewall_readonly_containment/2.0"
EXPECTED_PROFILES = ("Domain", "Private", "Public")
NETSH = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "netsh.exe"
MAX_OUTPUT_BYTES = 16 * 1024 * 1024
MAX_RULES = 4096


class FirewallAuditError(RuntimeError):
    """The effective firewall policy could not be proven restrictive."""


def _require(condition: Any, message: str) -> None:
    if not condition:
        raise FirewallAuditError(message)


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _normalized_path(value: str) -> str:
    return os.path.normcase(os.path.normpath(os.path.expandvars(value.strip())))


def parse_profile_output(text: str) -> dict[str, dict[str, str]]:
    profiles: dict[str, dict[str, str]] = {}
    current: str | None = None
    for raw in text.splitlines():
        line = raw.strip()
        match = re.fullmatch(r"(Domain|Private|Public) Profile Settings:", line)
        if match:
            current = match.group(1)
            profiles[current] = {}
            continue
        if current is None or not line or line.startswith("-") or ":" in line:
            continue
        pair = re.match(r"^(State|Firewall Policy)\s{2,}(.+?)\s*$", line)
        if pair:
            profiles[current][pair.group(1)] = pair.group(2)
    _require(set(profiles) == set(EXPECTED_PROFILES), "firewall profile roster is incomplete")
    for name in EXPECTED_PROFILES:
        _require(
            profiles[name].get("State") == "ON"
            and profiles[name].get("Firewall Policy") == "BlockInbound,AllowOutbound",
            f"firewall profile {name} is not enabled with default inbound Block",
        )
    return profiles


def parse_rule_output(text: str) -> list[dict[str, str]]:
    starts = [match.start() for match in re.finditer(r"(?m)^Rule Name:\s*", text)]
    _require(starts, "effective firewall rule output contains no rule blocks")
    starts.append(len(text))
    rules: list[dict[str, str]] = []
    for index in range(len(starts) - 1):
        block = text[starts[index] : starts[index + 1]]
        fields: dict[str, str] = {}
        for raw in block.splitlines():
            match = re.match(r"^([^:]+):\s*(.*?)\s*$", raw)
            if not match:
                continue
            key = match.group(1).strip()
            value = match.group(2).strip()
            _require(key not in fields, f"firewall rule repeats field {key!r}")
            fields[key] = value
        _require(
            all(name in fields for name in ("Rule Name", "Enabled", "Direction", "Profiles", "Action")),
            "effective firewall rule block is incomplete",
        )
        rules.append(fields)
        _require(len(rules) <= MAX_RULES, "effective firewall rule count exceeds its bound")
    return rules


def _port_applies(value: str, target_ports: set[int]) -> bool:
    if not target_ports:
        return True
    if value.casefold() == "any":
        return True
    for token in (item.strip() for item in value.split(",")):
        if token.isdigit() and int(token) in target_ports:
            return True
        range_match = re.fullmatch(r"(\d+)-(\d+)", token)
        if range_match and any(
            int(range_match.group(1)) <= port <= int(range_match.group(2))
            for port in target_ports
        ):
            return True
    return False


def applicable_allow_rules(
    rules: Sequence[Mapping[str, str]],
    *,
    executable_paths: Sequence[Path],
    target_ports: Sequence[int] = (),
) -> list[dict[str, str]]:
    targets = {_normalized_path(str(path.resolve(strict=True))) for path in executable_paths}
    ports = {int(item) for item in target_ports}
    result: list[dict[str, str]] = []
    for rule in rules:
        if not (
            rule.get("Enabled") == "Yes"
            and rule.get("Direction") == "In"
            and rule.get("Action") == "Allow"
            and rule.get("Protocol", "Any") in {"Any", "TCP"}
            and _port_applies(rule.get("LocalPort", "Any"), ports)
        ):
            continue
        program = rule.get("Program", "Any")
        service = rule.get("Service", "Any")
        exact_program = program.casefold() != "any" and _normalized_path(program) in targets
        unscoped_program = program.casefold() == "any" and service.casefold() in {"", "any"}
        if exact_program or (ports and unscoped_program):
            result.append(dict(rule))
    return result


def _run_netsh(arguments: Sequence[str]) -> dict[str, Any]:
    executable = NETSH.resolve(strict=True)
    command = [str(executable), *arguments]
    completed = subprocess.run(
        command,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        check=False,
        shell=False,
        timeout=30,
        creationflags=(subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0),
    )
    _require(
        completed.returncode == 0
        and not completed.stderr
        and len(completed.stdout) <= MAX_OUTPUT_BYTES,
        "read-only netsh query failed or exceeded its output bound",
    )
    try:
        text = completed.stdout.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise FirewallAuditError("netsh output is not strict UTF-8/ASCII") from exc
    return {
        "command": command,
        "command_sha256": _sha256_bytes("\0".join(command).encode("utf-8")),
        "return_code": completed.returncode,
        "stdout_sha256": _sha256_bytes(completed.stdout),
        "stdout_byte_count": len(completed.stdout),
        "stderr_sha256": _sha256_bytes(completed.stderr),
        "stderr_byte_count": len(completed.stderr),
        "text": text,
    }


def audit_firewall(
    *, executable_paths: Sequence[Path], target_ports: Sequence[int] = ()
) -> dict[str, Any]:
    _require(os.name == "nt", "Windows Firewall audit requires Windows")
    exact_paths = [path.resolve(strict=True) for path in executable_paths]
    _require(exact_paths and all(path.is_file() for path in exact_paths), "target executable is unsafe")
    ports = [int(item) for item in target_ports]
    _require(
        len(ports) == len(set(ports)) and all(1 <= item <= 65535 for item in ports),
        "target listener port roster is invalid",
    )
    profile_query = _run_netsh(("advfirewall", "show", "allprofiles"))
    rule_query = _run_netsh(
        ("advfirewall", "firewall", "show", "rule", "name=all", "verbose")
    )
    profiles = parse_profile_output(profile_query.pop("text"))
    rules = parse_rule_output(rule_query.pop("text"))
    applicable = applicable_allow_rules(
        rules, executable_paths=exact_paths, target_ports=ports
    )
    checks = {
        "read_only_queries_completed": True,
        "all_profiles_enabled": all(profiles[name]["State"] == "ON" for name in EXPECTED_PROFILES),
        "all_profiles_default_inbound_block": all(
            profiles[name]["Firewall Policy"] == "BlockInbound,AllowOutbound"
            for name in EXPECTED_PROFILES
        ),
        "effective_rule_inventory_nonempty": bool(rules),
        "no_applicable_enabled_inbound_allow_rule": not applicable,
        "firewall_mutation_performed": False,
    }
    return {
        "schema": SCHEMA,
        "accepted": all(checks.values()),
        "checks": checks,
        "netsh": {
            "path": str(NETSH.resolve(strict=True)),
            "sha256": _sha256_file(NETSH.resolve(strict=True)),
        },
        "target_executables": [
            {
                "path": str(path),
                "sha256": _sha256_file(path),
            }
            for path in exact_paths
        ],
        "target_tcp_ports": ports,
        "profiles": profiles,
        "effective_rule_count": len(rules),
        "applicable_enabled_inbound_allow_rules": applicable,
        "profile_query": profile_query,
        "rule_query": rule_query,
        "created_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
    }


def _write_new_yaml(path: Path, value: Mapping[str, Any]) -> None:
    if path.suffix.lower() not in {".yaml", ".yml"}:
        raise ValueError("Current firewall inspection output requires YAML")
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = yaml_io.dumps(value, sort_keys=True, max_bytes=MAX_OUTPUT_BYTES).encode("utf-8")
    with path.open("xb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    path.chmod(path.stat().st_mode & ~stat.S_IWUSR & ~stat.S_IWGRP & ~stat.S_IWOTH)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--executable", type=Path, action="append", required=True)
    result.add_argument("--port", type=int, action="append", default=[])
    result.add_argument("--output", type=Path, required=True)
    return result


def main(argv: Sequence[str] | None = None) -> int:
    args = parser().parse_args(argv)
    if args.output.suffix.lower() not in {".yaml", ".yml"}:
        raise ValueError("Current firewall inspection output requires YAML")
    try:
        report = audit_firewall(
            executable_paths=args.executable,
            target_ports=args.port,
        )
    except Exception as exc:
        report = {
            "schema": SCHEMA,
            "accepted": False,
            "checks": {"firewall_mutation_performed": False},
            "error": {"type": type(exc).__name__, "message": str(exc)},
            "created_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        }
    _write_new_yaml(args.output, report)
    print(yaml_io.dumps({"accepted": report.get("accepted") is True, "output": str(args.output)}))
    return 0 if report.get("accepted") is True else 3


if __name__ == "__main__":
    raise SystemExit(main())
