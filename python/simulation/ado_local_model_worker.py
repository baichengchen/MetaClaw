"""Optional local Transformers worker for the ADO selection-model provider.

This script is launched by ``metaclaw_core.ado.local_model.LocalModelProvider``
as a hidden child in the configured model-serving interpreter. It loads one
local model once (``local_files_only=True``, offline environment, no remote
code) and serves JSON lines on stdin/stdout. It imports torch and transformers
only inside ``main()`` and never imports ``metaclaw_core``; the provider stays
stdlib-only and this runtime stays optional.

Wire (one UTF-8 JSON object per line; see tmp/harp-self-contained/PROVIDER_INTERFACE.md):

    worker ->  {"event": "ready", ...identity and load receipt...}
    -> worker  {"op": "generate", "id", "messages", "max_new_tokens", "max_input_tokens", "seed"}
    worker ->  {"event": "result", "id", "text", "input_tokens", "output_tokens",
                "finish_reason": "eos|length", ...timings and memory...}
    -> worker  {"op": "cancel", "id"}      -> {"event": "cancelled", "id", ...} for the in-flight id
    -> worker  {"op": "count", "id", "text" | "messages"} -> {"event": "count", "id", "tokens", "framed"}
    -> worker  {"op": "ping", "id"}        -> {"event": "pong", "id", "busy"} (answered during generation)
    -> worker  {"op": "shutdown", "id"}    -> {"event": "bye", "id"} then exit 0
    worker ->  {"event": "error", "id", "code", "error"}  (the worker stays alive)

Rules: greedy decoding (``do_sample=False``), ``use_cache=True``, thinking disabled in the chat
template, end-of-turn ids resolved from the tokenizer, input over the cap refused before any
generation, ``max_new_tokens`` clamped to the cap, strictly serial requests. The architecture
class is resolved from the model's ``config.json`` ``architectures[0]`` through the installed
``transformers`` namespace, so a different checkpoint class cannot be substituted silently.
A cancel is observed once per decoding step through a ``StoppingCriteria``.

The model path, device, dtype, attention implementation and caps are command-line
configuration; nothing here names a developer-specific location.
"""
from __future__ import annotations

import argparse
import json
import os
import queue
import sys
import threading
import time

READY_EVENT = "ready"
DEFAULT_MAX_NEW_TOKENS_CAP = 200
DEFAULT_MAX_INPUT_TOKENS_CAP = 4096


def _parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-path", required=True, help="local checkpoint directory (configuration)")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    parser.add_argument("--attn", default="sdpa", help="attention implementation passed to from_pretrained")
    parser.add_argument("--max-new-tokens-cap", type=int, default=DEFAULT_MAX_NEW_TOKENS_CAP)
    parser.add_argument("--max-input-tokens-cap", type=int, default=DEFAULT_MAX_INPUT_TOKENS_CAP)
    return parser.parse_args(argv)


class _Emitter:
    """Serialised stdout writer shared by the main loop and the stdin reader thread."""

    def __init__(self, stream):
        self._stream = stream
        self._lock = threading.Lock()

    def __call__(self, obj: dict) -> None:
        line = json.dumps(obj, ensure_ascii=True) + "\n"
        with self._lock:
            self._stream.write(line)
            self._stream.flush()


def _rss_mib():
    try:
        import psutil  # optional; absent -> None

        return round(psutil.Process().memory_info().rss / (1024 * 1024), 1)
    except Exception:  # noqa: BLE001 - measurement only
        return None


def _reader(stdin, inbox: queue.Queue, emit: _Emitter, state: dict) -> None:
    """Parse stdin lines; answer ping/cancel immediately, queue everything else."""
    for raw in stdin:
        raw = raw.strip()
        if not raw:
            continue
        try:
            message = json.loads(raw)
        except json.JSONDecodeError as exc:
            emit({"event": "error", "id": None, "code": "bad_request", "error": f"bad request json: {exc}"})
            continue
        if not isinstance(message, dict):
            emit({"event": "error", "id": None, "code": "bad_request", "error": "request must be an object"})
            continue
        op, rid = message.get("op"), message.get("id")
        if op == "ping":
            emit({"event": "pong", "id": rid, "busy": state["current"] is not None})
            continue
        if op == "cancel":
            with state["lock"]:
                in_flight = state["current"] == rid and rid is not None
                if in_flight:
                    state["cancel"].set()
            if not in_flight:
                emit({"event": "error", "id": rid, "code": "not_in_flight", "error": "cancel target is not in flight"})
            continue
        if op == "shutdown":
            with state["lock"]:
                state["shutdown"] = True
                state["cancel"].set()
        inbox.put(message)
    inbox.put(None)


def main(argv=None) -> int:
    args = _parse_args(argv)
    # Offline before transformers is imported: no hub lookups, no downloads.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    emit = _Emitter(sys.stdout)

    import torch
    import transformers
    from transformers import AutoConfig, AutoTokenizer, StoppingCriteria, StoppingCriteriaList

    model_path = os.path.abspath(args.model_path)
    if not os.path.isfile(os.path.join(model_path, "config.json")):
        emit({"event": "error", "id": None, "code": "startup", "error": f"no config.json under {model_path}"})
        return 3
    try:
        config = AutoConfig.from_pretrained(model_path, local_files_only=True, trust_remote_code=False)
        architectures = list(getattr(config, "architectures", None) or [])
        if not architectures:
            raise ValueError("config.json declares no architectures")
        architecture = architectures[0]
        model_class = getattr(transformers, architecture, None)
        if model_class is None:
            raise ValueError(f"architecture {architecture!r} is not a class of the installed transformers")
        dtype = getattr(torch, args.dtype)
        use_cuda = args.device.startswith("cuda")
        if use_cuda and not torch.cuda.is_available():
            raise RuntimeError("cuda device requested but torch.cuda.is_available() is false")
        t0 = time.perf_counter()
        tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, trust_remote_code=False)
        t1 = time.perf_counter()
        model = model_class.from_pretrained(model_path, dtype=dtype, device_map=args.device,
                                            local_files_only=True, trust_remote_code=False,
                                            attn_implementation=args.attn)
        model.eval()
        t2 = time.perf_counter()
    except Exception as exc:  # noqa: BLE001 - reported on the wire, then exit
        emit({"event": "error", "id": None, "code": "startup", "error": f"{type(exc).__name__}: {exc}"[:2000]})
        return 3
    if use_cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    eos_ids = []
    for token_text in ("<|im_end|>", "<|endoftext|>", "<end_of_turn>", "<eos>"):
        token_id = tokenizer.convert_tokens_to_ids(token_text)
        if isinstance(token_id, int) and token_id >= 0 and token_id not in eos_ids:
            eos_ids.append(token_id)
    if tokenizer.eos_token_id is not None and tokenizer.eos_token_id not in eos_ids:
        eos_ids.append(int(tokenizer.eos_token_id))
    if not eos_ids:
        emit({"event": "error", "id": None, "code": "startup", "error": "tokenizer exposes no end-of-sequence id"})
        return 3
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_ids[-1]
    caps = {"max_new_tokens": int(args.max_new_tokens_cap), "max_input_tokens": int(args.max_input_tokens_cap)}

    def gpu(stat):
        return round(getattr(torch.cuda, stat)() / 2**20, 1) if use_cuda else None

    emit({
        "event": READY_EVENT, "pid": os.getpid(), "model_path": model_path,
        "architecture": type(model).__name__, "model_module": type(model).__module__,
        "model_type": getattr(config, "model_type", None), "parameter_count": int(sum(p.numel() for p in model.parameters())),
        "dtype": str(dtype), "device": args.device, "attn_implementation": getattr(model.config, "_attn_implementation", None),
        "tokenizer_class": type(tokenizer).__name__, "has_chat_template": bool(getattr(tokenizer, "chat_template", None)),
        "eos_token_ids": eos_ids, "pad_token_id": int(pad_id), "caps": caps,
        "tokenizer_load_s": round(t1 - t0, 3), "model_load_s": round(t2 - t1, 3), "cold_load_total_s": round(t2 - t0, 3),
        "gpu_alloc_after_load_mib": gpu("memory_allocated"), "gpu_reserved_after_load_mib": gpu("memory_reserved"),
        "rss_after_load_mib": _rss_mib(), "torch": torch.__version__, "transformers": transformers.__version__,
        "decoding": {"do_sample": False, "use_cache": True, "enable_thinking": False, "trust_remote_code": False,
                     "local_files_only": True},
    })

    state = {"current": None, "cancel": threading.Event(), "shutdown": False, "lock": threading.Lock()}
    inbox: queue.Queue = queue.Queue()
    threading.Thread(target=_reader, args=(sys.stdin, inbox, emit, state), daemon=True).start()

    class _CancelCriteria(StoppingCriteria):
        def __call__(self, input_ids, scores, **kwargs):
            return torch.full((input_ids.shape[0],), state["cancel"].is_set(), dtype=torch.bool, device=input_ids.device)

    def framed(messages):
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)

    while True:
        request = inbox.get()
        if request is None:
            return 0  # stdin EOF: the owner is gone; exit without a bye.
        op, rid = request.get("op"), request.get("id")
        if op == "shutdown":
            emit({"event": "bye", "id": rid})
            return 0
        if op == "count":
            try:
                if isinstance(request.get("messages"), list):
                    tokens = int(len(tokenizer(framed(request["messages"]), add_special_tokens=False)["input_ids"]))
                    emit({"event": "count", "id": rid, "tokens": tokens, "framed": True})
                else:
                    tokens = int(len(tokenizer(str(request.get("text", "")), add_special_tokens=False)["input_ids"]))
                    emit({"event": "count", "id": rid, "tokens": tokens, "framed": False})
            except Exception as exc:  # noqa: BLE001
                emit({"event": "error", "id": rid, "code": "count", "error": f"{type(exc).__name__}: {exc}"[:800]})
            continue
        if op != "generate":
            emit({"event": "error", "id": rid, "code": "unknown_op", "error": f"unknown op {op!r}"})
            continue
        try:
            messages = request["messages"]
            if not isinstance(messages, list) or not messages or not all(
                    isinstance(m, dict) and isinstance(m.get("role"), str) and isinstance(m.get("content"), str) for m in messages):
                raise ValueError("messages must be a non-empty list of {role, content} text entries")
            requested_new = int(request.get("max_new_tokens", caps["max_new_tokens"]))
            max_new = max(1, min(requested_new, caps["max_new_tokens"]))
            max_in = max(1, min(int(request.get("max_input_tokens", caps["max_input_tokens"])), caps["max_input_tokens"]))
            seed = request.get("seed")
            encoded = tokenizer(framed(messages), return_tensors="pt", add_special_tokens=False)
            n_in = int(encoded["input_ids"].shape[1])
            if n_in > max_in:
                emit({"event": "error", "id": rid, "code": "input_too_large", "input_tokens": n_in,
                      "error": f"input_tokens {n_in} exceeds max_input_tokens {max_in}; refused before generation"})
                continue
            encoded = {k: v.to(model.device) for k, v in encoded.items()}
            if isinstance(seed, int):
                torch.manual_seed(seed)  # recorded; greedy decoding is seed-independent
            with state["lock"]:
                state["cancel"].clear()
                state["current"] = rid
            if use_cuda:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            with torch.inference_mode():
                output = model.generate(**encoded, max_new_tokens=max_new, do_sample=False, eos_token_id=eos_ids,
                                        pad_token_id=pad_id, use_cache=True,
                                        stopping_criteria=StoppingCriteriaList([_CancelCriteria()]))
            if use_cuda:
                torch.cuda.synchronize()
            t1 = time.perf_counter()
            with state["lock"]:
                cancelled = state["cancel"].is_set()
                state["current"] = None
            generated = output[0, n_in:]
            n_out = int(generated.shape[0])
            elapsed = t1 - t0
            if cancelled:
                emit({"event": "cancelled", "id": rid, "input_tokens": n_in, "output_tokens": n_out,
                      "generate_s": round(elapsed, 3)})
                continue
            finish = "eos" if (n_out > 0 and int(generated[-1]) in eos_ids) else "length"
            emit({
                "event": "result", "id": rid, "text": tokenizer.decode(generated, skip_special_tokens=True),
                "input_tokens": n_in, "output_tokens": n_out, "finish_reason": finish,
                "max_new_tokens_applied": max_new, "max_new_tokens_requested": requested_new,
                "generate_s": round(elapsed, 3), "tokens_per_s": round(n_out / elapsed, 2) if elapsed > 0 else None,
                "peak_gpu_alloc_mib": gpu("max_memory_allocated"), "peak_gpu_reserved_mib": gpu("max_memory_reserved"),
                "rss_mib": _rss_mib(), "seed": seed if isinstance(seed, int) else None,
            })
        except Exception as exc:  # noqa: BLE001 - one request fails, the worker survives
            with state["lock"]:
                state["current"] = None
            emit({"event": "error", "id": rid, "code": "generation", "error": f"{type(exc).__name__}: {exc}"[:800]})
        # A shutdown received during generation cancelled it; its request is next in the inbox.


if __name__ == "__main__":
    raise SystemExit(main())
