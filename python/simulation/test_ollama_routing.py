"""
Benchmark MetaClaw command routing with a local Ollama model.

Default smoke mode keeps the sample set short and skips cleanly when Ollama is
not reachable. Use --full or METACLAW_RUN_OLLAMA_BENCH=1 for the larger live
benchmark sweep.
"""
import argparse
import os
from pathlib import Path
from datetime import datetime, timezone
import uuid
import random
import sys
import time
from typing import Dict, List, Sequence

import requests
from metaclaw_core import yaml_io

MODEL_CONTRACT = 'metaclaw.routing-answer/yaml/2'
REPORT_SCHEMA = 'metaclaw.routing-evaluation/2'

OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_TAGS_URL = "http://localhost:11434/api/tags"
DEFAULT_MODEL = "gemma3:1b"
DEFAULT_TIMEOUT_S = 15.0
DEFAULT_SMOKE_SAMPLE_SIZE = 5
DEFAULT_FULL_SAMPLE_SIZE = 50
DATASET_DIR = os.path.dirname(__file__)
DATASET_CANDIDATES = [
    os.path.join(DATASET_DIR, "test_command_dataset_100k.yaml"),
    os.path.join(DATASET_DIR, "test_command_dataset.yaml"),
    os.path.join(DATASET_DIR, "test_command_dataset_100k.json"),
    os.path.join(DATASET_DIR, "test_command_dataset.json"),
]


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run MetaClaw command routing checks.")
    parser.add_argument("sample_size", nargs="?", type=int, help="Override the sampled case count.")
    parser.add_argument("--full", action="store_true", help="Run the larger live benchmark.")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Ollama model name.")
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_S, help="HTTP timeout in seconds.")
    parser.add_argument("--seed", type=int, default=7, help="Deterministic sampling seed.")
    parser.add_argument("--dataset", type=Path, help="Explicit YAML dataset or retained original JSON input.")
    parser.add_argument("--output-dir", type=Path, help="New report directory; defaults under repository tmp.")
    return parser.parse_args(argv)


def full_mode_requested(args: argparse.Namespace) -> bool:
    return args.full or os.environ.get("METACLAW_RUN_OLLAMA_BENCH") == "1"


def selected_sample_size(args: argparse.Namespace, full_mode: bool) -> int:
    if args.sample_size is not None:
        return max(1, args.sample_size)
    return DEFAULT_FULL_SAMPLE_SIZE if full_mode else DEFAULT_SMOKE_SAMPLE_SIZE


def ollama_available(timeout_s: float) -> bool:
    try:
        response = requests.get(OLLAMA_TAGS_URL, timeout=timeout_s)
        return response.ok
    except requests.RequestException:
        return False


def load_dataset(path=None) -> tuple[str, List[dict]]:
    dataset_path = Path(path or next((candidate for candidate in DATASET_CANDIDATES if os.path.exists(candidate)), DATASET_CANDIDATES[0]))
    if dataset_path.suffix.lower() not in {'.yaml', '.yml', '.json'}:
        raise ValueError('Expected current YAML or explicit original JSON dataset')
    # Original JSON is a read-only flow-data input; malformed selected YAML
    # never searches an older candidate or repairs the dataset.
    cases = yaml_io.read_yaml(dataset_path, max_bytes=128*1024*1024, max_nodes=8_000_000)
    if not isinstance(cases, list) or not cases:
        raise ValueError('Dataset must be a nonempty case sequence')
    for case in cases:
        if (not isinstance(case, dict) or any(not isinstance(case.get(key), str)
                for key in ('input', 'expected_action', 'expected_skill', 'category'))
                or not isinstance(case.get('expected_params'), dict)):
            raise ValueError('Invalid command dataset case')
    return str(dataset_path), cases


def sample_cases(all_cases: Sequence[dict], sample_size: int, seed: int) -> List[dict]:
    rng = random.Random(seed)
    categories: Dict[str, List[dict]] = {}
    for case in all_cases:
        categories.setdefault(case["category"], []).append(case)

    samples: List[dict] = []
    per_category = max(1, sample_size // max(1, len(categories)))
    for category, entries in sorted(categories.items()):
        if len(entries) <= per_category:
            samples.extend(entries)
        else:
            samples.extend(rng.sample(entries, per_category))
    rng.shuffle(samples)
    return samples[:sample_size]


SKILLS_INFO = """Available skills:
- automs (60 GHz, split_ring_resonator, reflective, implemented)
- millimirror (60 GHz, passive_cuboid, reflective, implemented)
- metasight (77 GHz, passive_cuboid, reflective, implemented)"""


def build_prompt(user_input: str) -> str:
    return f"""You are MetaClaw's command-console planner for metasurface design and HFSS workflows.
Contract: {MODEL_CONTRACT}. Return one YAML mapping only, without code fences or prose.
Use these fields and types:
disposition: "deny|chat|clarify|plan"
reply: "<short reply>"
skill: "<skill key or empty>"
parameters: {{}}
tasks: []
Quote parameter strings so their original values are preserved. Each task is a mapping.

Rules:
1. If not relevant to metasurfaces/HFSS/simulation, set disposition to "deny".
2. If conversational/explanatory, set disposition to "chat".
3. If actionable, set disposition to "plan" and emit tasks.
4. Extract parameters: frequency_ghz, substrate_er, substrate_thickness, cell_width, cell_height, substrate_material, metal_material.
5. Task actions: simulate, model, fabricate, help, status, list_skills, start_hfss, close_hfss, run_simulation, generate_reports.

{SKILLS_INFO}

User input document:
{yaml_io.dumps({'user_input':user_input})}"""


def query_ollama(prompt: str, model: str, timeout_s: float) -> str:
    try:
        response = requests.post(
            OLLAMA_URL,
            json={
                "model": model,
                "prompt": prompt,
                "stream": False,
                "options": {"temperature": 0.1, "num_predict": 280},
            },
            timeout=timeout_s,
        )
        response.raise_for_status()
        return response.json().get("response", "")
    except Exception as exc:  # pragma: no cover - covered by smoke/full execution
        return f"ERROR: {exc}"


def parse_reply(text: str):
    """Strict bounded YAML2 reply; no fence or substring repair."""
    try:
        value = yaml_io.loads(text, max_bytes=64*1024)
        if (not isinstance(value, dict) or set(value) != {'disposition','reply','skill','parameters','tasks'}
                or value['disposition'] not in {'deny','chat','clarify','plan'}
                or not isinstance(value['reply'], str) or not isinstance(value['skill'], str)
                or not isinstance(value['parameters'], dict) or not isinstance(value['tasks'], list)
                or any(not isinstance(task, dict) or not isinstance(task.get('params', {}), dict)
                       or not isinstance(task.get('skill', ''), str) for task in value['tasks'])):
            return None
        return value
    except (ValueError, TypeError):
        return None


def run_benchmark(samples: Sequence[dict], model: str, timeout_s: float):
    print(f"Testing {len(samples)} commands with {model}...", flush=True)
    print(f"{'=' * 80}", flush=True)

    results = {"correct": 0, "wrong": 0, "parse_fail": 0, "error": 0}
    category_results = {}
    failures = []

    for index, case in enumerate(samples):
        inp = case["input"]
        expected_action = case["expected_action"]
        expected_skill = case["expected_skill"]
        expected_params = case["expected_params"]
        category = case["category"]

        category_results.setdefault(category, {"correct": 0, "wrong": 0, "parse_fail": 0, "total": 0})
        category_results[category]["total"] += 1

        prompt = build_prompt(inp)
        started_at = time.time()
        raw = query_ollama(prompt, model, timeout_s)
        duration_s = time.time() - started_at

        if raw.startswith("ERROR:"):
            results["error"] += 1
            print(f"[{index + 1}/{len(samples)}] ERROR ({duration_s:.1f}s): {inp[:60]}", flush=True)
            continue

        parsed = parse_reply(raw)
        if not parsed:
            results["parse_fail"] += 1
            category_results[category]["parse_fail"] += 1
            print(f"[{index + 1}/{len(samples)}] PARSE_FAIL ({duration_s:.1f}s): {inp[:60]}", flush=True)
            print(f"  Raw: {raw[:100]}", flush=True)
            continue

        disposition = parsed.get("disposition", "")
        skill = parsed.get("skill", "")
        params = parsed.get("parameters", {})
        tasks = parsed.get("tasks", [])
        task_dicts = [task for task in tasks if isinstance(task, dict)]

        correct = True
        issues = []

        if expected_action in ("deny", "unknown"):
            if disposition not in ("deny", "clarify"):
                correct = False
                issues.append(f"expected deny/clarify, got {disposition}")
        elif expected_action == "chat":
            if disposition not in ("chat", "deny"):
                correct = False
                issues.append(f"expected chat, got {disposition}")
        elif expected_action == "clarify":
            if disposition not in ("clarify", "plan", "chat"):
                correct = False
                issues.append(f"expected clarify/plan, got {disposition}")
        else:
            if disposition != "plan":
                correct = False
                issues.append(f"expected plan, got {disposition}")

        if expected_skill and disposition == "plan":
            found_skill = skill or ""
            if task_dicts:
                found_skill = task_dicts[0].get("skill", "") or found_skill
            if found_skill.lower() != expected_skill.lower():
                correct = False
                issues.append(f"skill: expected {expected_skill}, got {found_skill}")

        if expected_params and disposition == "plan":
            merged_params = dict(params)
            for task in task_dicts:
                merged_params.update(task.get("params", {}))
            for key, value in expected_params.items():
                if key not in merged_params:
                    correct = False
                    issues.append(f"missing param {key}={value}")
                elif str(merged_params[key]) != str(value):
                    correct = False
                    issues.append(f"param {key}: expected {value}, got {merged_params[key]}")

        if correct:
            results["correct"] += 1
            category_results[category]["correct"] += 1
            status = "OK"
        else:
            results["wrong"] += 1
            category_results[category]["wrong"] += 1
            status = "FAIL"
            failures.append({"input": inp, "category": category, "issues": issues, "response": parsed})

        if not correct or index < 10:
            print(f"[{index + 1}/{len(samples)}] {status} ({duration_s:.1f}s) [{category}]: {inp[:60]}", flush=True)
            for issue in issues:
                print(f"  ! {issue}", flush=True)

    return results, category_results, failures


def report_results(results: dict, category_results: dict, failures: Sequence[dict], sample_count: int, *, output_dir: Path):
    print(f"\n{'=' * 80}", flush=True)
    print(f"RESULTS ({sample_count} samples):", flush=True)
    print(f"  Correct:    {results['correct']} ({100 * results['correct'] / sample_count:.1f}%)", flush=True)
    print(f"  Wrong:      {results['wrong']} ({100 * results['wrong'] / sample_count:.1f}%)", flush=True)
    print(f"  Parse fail: {results['parse_fail']} ({100 * results['parse_fail'] / sample_count:.1f}%)", flush=True)
    print(f"  Error:      {results['error']} ({100 * results['error'] / sample_count:.1f}%)", flush=True)

    print("\nPer-category accuracy:", flush=True)
    for category, category_result in sorted(category_results.items()):
        total = category_result["total"]
        correct = category_result["correct"]
        pct = 100 * correct / total if total else 0
        print(
            f"  {category:25s}: {correct}/{total} ({pct:.0f}%) correct, "
            f"{category_result['parse_fail']} parse failures",
            flush=True,
        )

    report_path = Path(output_dir) / 'routing-report.yaml'
    yaml_io.write_yaml(report_path, dict(schema=REPORT_SCHEMA, model_contract=MODEL_CONTRACT,
        sample_count=sample_count, results=results, categories=category_results,
        first_failures=list(failures)[:100], failure_examples_limit=100,
        qualification='Development routing observations; not comparable to original JSON-answer reports'))
    print(f"\nReport saved to {report_path}", flush=True)
    return report_path


def main(argv=None) -> int:
    args = parse_args(argv)
    run_full = full_mode_requested(args)
    sample_size = selected_sample_size(args, run_full)
    output_dir = args.output_dir or (Path(__file__).resolve().parents[2] / 'tmp' / 'routing-research' /
        (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ') + '-' + uuid.uuid4().hex[:8]))
    if output_dir.exists():
        raise ValueError('Existing routing reports cannot be overwritten')

    if not ollama_available(args.timeout):
        if run_full:
            print("ERROR: Ollama is not reachable at http://localhost:11434.", flush=True)
            return 1
        print("SKIP: Ollama is not reachable; smoke routing benchmark skipped.", flush=True)
        return 0

    dataset_path, all_cases = load_dataset(args.dataset)
    samples = sample_cases(all_cases, sample_size, args.seed)
    print(
        f"Running {'full' if run_full else 'smoke'} routing benchmark from {os.path.basename(dataset_path)} "
        f"with {len(samples)} sample(s) using {args.model}.",
        flush=True,
    )

    results, category_results, failures = run_benchmark(samples, args.model, args.timeout)
    report_results(results, category_results, failures, len(samples), output_dir=output_dir)

    if results["correct"] + results["wrong"] + results["parse_fail"] == 0 and results["error"] > 0:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
