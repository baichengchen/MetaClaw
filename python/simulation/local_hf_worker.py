"""Persistent YAML/1 framed worker for reviewed local-HF planner inference.

The Node control plane owns this process and sends bounded request objects over
stdin. The Transformers model remains cached in ``llm_handler`` between calls.
No request field is interpreted as code or a command.
"""
from __future__ import annotations

import hashlib
import os
import re
import sys
from typing import Any, Dict, Optional
from metaclaw_core.yaml_io import dumps, loads, YamlError

try:
    from .llm_handler import _raw_local_hf_worker_call as _raw_llm_call
    from .local_hf_checkpoint import (
        CHECKPOINT_MANIFEST_NAME,
        resolve_checkpoint_manifest,
        PLANNER_CONFORMANCE_CORPUS_SHA256,
        PLANNER_SCHEMA_VERSION,
        VerifiedLocalHfCheckpoint,
        _is_link_or_reparse,
        local_hf_planner_execution_policy,
        verify_local_hf_checkpoint,
    )
except ImportError:  # Direct execution from python/simulation.
    from llm_handler import _raw_local_hf_worker_call as _raw_llm_call  # type: ignore
    from local_hf_checkpoint import (  # type: ignore
        CHECKPOINT_MANIFEST_NAME,
        resolve_checkpoint_manifest,
        PLANNER_CONFORMANCE_CORPUS_SHA256,
        PLANNER_SCHEMA_VERSION,
        VerifiedLocalHfCheckpoint,
        _is_link_or_reparse,
        local_hf_planner_execution_policy,
        verify_local_hf_checkpoint,
    )


MAX_REQUEST_BYTES = 1_048_576
MAX_HEADER_BYTES = 64
FRAME_PREFIX = b"METACLAW-YAML/1 "
MAX_PROMPT_CHARS = 128_000
MAX_SYSTEM_CHARS = 32_000
_SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
_VERIFIED_CHECKPOINT: Optional[VerifiedLocalHfCheckpoint] = None


def _verified_checkpoint() -> VerifiedLocalHfCheckpoint:
    global _VERIFIED_CHECKPOINT
    if _VERIFIED_CHECKPOINT is None:
        _VERIFIED_CHECKPOINT = verify_local_hf_checkpoint(
            os.environ.get("METACLAW_LOCAL_HF_MODEL_PATH", ""),
            expected_planner_schema=PLANNER_SCHEMA_VERSION,
        )
    return _VERIFIED_CHECKPOINT


def _sha256_file(path: Any) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _assert_control_files_unchanged(checkpoint: VerifiedLocalHfCheckpoint) -> None:
    current: Optional[VerifiedLocalHfCheckpoint] = checkpoint
    while current is not None:
        if _is_link_or_reparse(current.root) or not current.root.is_dir():
            raise RuntimeError("checkpoint root changed after worker verification")
        manifest = current.manifest_path or current.root / CHECKPOINT_MANIFEST_NAME
        if resolve_checkpoint_manifest(current.root) != manifest:
            raise RuntimeError("checkpoint manifest selection changed after worker verification")
        if _sha256_file(manifest) != current.manifest_sha256:
            raise RuntimeError("checkpoint manifest chain changed after worker verification")
        certification = current.planner_certification
        if certification is not None and (
            _sha256_file(certification.evaluation_report)
            != certification.evaluation_report_sha256
        ):
            raise RuntimeError("checkpoint evaluation report changed after worker verification")
        for bound_path, expected_sha256 in current.bound_files:
            try:
                bound_path.resolve(strict=True).relative_to(current.root)
            except (FileNotFoundError, OSError, ValueError) as exc:
                raise RuntimeError(
                    "checkpoint bound-file path changed after worker verification"
                ) from exc
            if _is_link_or_reparse(bound_path) or not bound_path.is_file():
                raise RuntimeError(
                    "checkpoint bound file changed type after worker verification"
                )
            if _sha256_file(bound_path) != expected_sha256:
                raise RuntimeError(
                    "checkpoint bound file changed after worker verification"
                )
        current = current.base_model


def _request_planner_policy(payload: Dict[str, Any]) -> Dict[str, Any]:
    context = payload.get("planner_context")
    if context is None:
        return {
            "mode": "plan_only",
            "canonical_solve_eligible": False,
            "reason": "trusted planner context was not supplied",
        }
    if not isinstance(context, dict) or set(context) != {
        "planner_schema_version",
        "tool_registry_sha256",
        "fixture_corpus_sha256",
    }:
        raise ValueError("planner_context must contain exactly the registered planner digests")
    if context.get("planner_schema_version") != PLANNER_SCHEMA_VERSION:
        raise ValueError("planner_context schema does not match this worker")
    tool_registry_sha256 = context.get("tool_registry_sha256")
    fixture_corpus_sha256 = context.get("fixture_corpus_sha256")
    if not isinstance(tool_registry_sha256, str) or not _SHA256_PATTERN.fullmatch(
        tool_registry_sha256
    ):
        raise ValueError("planner_context.tool_registry_sha256 is invalid")
    if fixture_corpus_sha256 != PLANNER_CONFORMANCE_CORPUS_SHA256:
        raise ValueError("planner_context fixture corpus does not match this worker")
    checkpoint = _verified_checkpoint()
    _assert_control_files_unchanged(checkpoint)
    return local_hf_planner_execution_policy(
        checkpoint,
        tool_registry_sha256=tool_registry_sha256,
        fixture_corpus_sha256=fixture_corpus_sha256,
    )


def _write(payload: Dict[str, Any]) -> None:
    try:
        body = dumps(payload, max_bytes=MAX_REQUEST_BYTES).encode("utf-8")
    except YamlError:
        body = dumps({"id": payload.get("id"), "ok": False, "error": "response exceeds the YAML data limit"}).encode("utf-8")
    sys.stdout.buffer.write(FRAME_PREFIX + str(len(body)).encode("ascii") + b"\n" + body)
    sys.stdout.buffer.flush()


def _handle(payload: object) -> Dict[str, Any]:
    if not isinstance(payload, dict):
        return {"id": None, "ok": False, "error": "request must be a YAML mapping"}
    unsupported = sorted(
        set(payload) - {"id", "prompt", "system", "max_tokens", "planner_context", "deterministic"}
    )
    if unsupported:
        return {
            "id": payload.get("id") if isinstance(payload.get("id"), str) else None,
            "ok": False,
            "error": f"request contains unsupported field(s): {', '.join(unsupported)}",
        }
    request_id = payload.get("id")
    if not isinstance(request_id, str) or not request_id or len(request_id) > 128:
        return {"id": None, "ok": False, "error": "request id is invalid"}

    prompt = payload.get("prompt")
    system = payload.get("system", "You are a strict MetaClaw routing model. Return only the requested YAML mapping.")
    if not isinstance(prompt, str) or len(prompt) > MAX_PROMPT_CHARS:
        return {"id": request_id, "ok": False, "error": "prompt is invalid or too large"}
    if not isinstance(system, str) or len(system) > MAX_SYSTEM_CHARS:
        return {"id": request_id, "ok": False, "error": "system prompt is invalid or too large"}

    raw_max_tokens = payload.get("max_tokens", 800)
    if not isinstance(raw_max_tokens, int) or not 1 <= raw_max_tokens <= 4096:
        return {"id": request_id, "ok": False, "error": "max_tokens must be between 1 and 4096"}

    deterministic = payload.get("deterministic", True)
    if deterministic is not True:
        return {
            "id": request_id,
            "ok": False,
            "error": "local planner inference must be deterministic",
        }
    try:
        planner_policy = _request_planner_policy(payload)
    except Exception as exc:
        return {
            "id": request_id,
            "ok": False,
            "error": f"local_hf checkpoint policy failed: {exc}",
        }

    previous_max_tokens = os.environ.get("LOCAL_HF_MAX_NEW_TOKENS")
    previous_do_sample = os.environ.get("LOCAL_HF_DO_SAMPLE")
    os.environ["LOCAL_HF_MAX_NEW_TOKENS"] = str(raw_max_tokens)
    os.environ["LOCAL_HF_DO_SAMPLE"] = "0"
    try:
        text = _raw_llm_call(prompt, system=system, provider_override="local_hf")
    except Exception as exc:  # Keep the worker alive for a later reviewed request.
        return {"id": request_id, "ok": False, "error": f"local_hf inference failed: {exc}"}
    finally:
        if previous_max_tokens is None:
            os.environ.pop("LOCAL_HF_MAX_NEW_TOKENS", None)
        else:
            os.environ["LOCAL_HF_MAX_NEW_TOKENS"] = previous_max_tokens
        if previous_do_sample is None:
            os.environ.pop("LOCAL_HF_DO_SAMPLE", None)
        else:
            os.environ["LOCAL_HF_DO_SAMPLE"] = previous_do_sample
    if str(text).startswith("[Local Hugging Face error]"):
        return {"id": request_id, "ok": False, "error": str(text)}
    if payload.get("planner_context") is not None:
        try:
            # Close the policy-report TOCTOU window.  A certification can be
            # revoked while a long inference is running; never return the
            # previously computed solve policy unless the complete manifest
            # and evaluation-report chain is still byte-identical.
            _assert_control_files_unchanged(_verified_checkpoint())
        except Exception as exc:
            return {
                "id": request_id,
                "ok": False,
                "error": f"local_hf checkpoint changed during inference: {exc}",
            }
    return {
        "id": request_id,
        "ok": True,
        "text": str(text),
        "planner_policy": planner_policy,
    }


def main() -> int:
    while True:
        header = sys.stdin.buffer.readline(MAX_HEADER_BYTES + 1)
        if not header:
            return 0
        match = re.fullmatch(rb"METACLAW-YAML/1 ([1-9][0-9]{0,6})\n", header)
        if match is None:
            _write({"id": None, "ok": False, "error": "invalid YAML/1 request framing"})
            return 2
        size = int(match[1])
        if size > MAX_REQUEST_BYTES:
            _write({"id": None, "ok": False, "error": "request exceeds 1 MiB"})
            return 2
        raw = sys.stdin.buffer.read(size)
        if len(raw) != size:
            _write({"id": None, "ok": False, "error": "truncated YAML request frame"})
            return 2
        try:
            request = loads(raw, max_bytes=MAX_REQUEST_BYTES)
        except (UnicodeDecodeError, YamlError):
            _write({"id": None, "ok": False, "error": "request is not valid UTF-8 YAML"})
            return 2
        _write(_handle(request))


if __name__ == "__main__":
    raise SystemExit(main())
