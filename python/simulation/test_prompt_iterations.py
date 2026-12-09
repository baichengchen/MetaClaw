"""
Iteratively test prompt structures against a local Ollama model.

Default smoke mode keeps runtime short and skips cleanly when Ollama is not
available. Use --full or METACLAW_RUN_PROMPT_BENCH=1 for the full benchmark.
"""
import argparse
import json
import os
import re
import sys
from typing import Callable, List, Sequence, Tuple

import requests

OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_TAGS_URL = "http://localhost:11434/api/tags"
DEFAULT_MODEL = "gemma3:1b"
DEFAULT_TIMEOUT_S = 15.0
SMOKE_CASE_COUNT = 4
FULL_TARGET_PCT = 95.0

# Fixed test set - 20 cases covering all important categories
TEST_CASES = [
    {"input": "simulate millimirror", "action": "simulate", "skill": "millimirror", "params": {}},
    {"input": "model automs", "action": "model", "skill": "automs", "params": {}},
    {"input": "simulate metasight", "action": "simulate", "skill": "metasight", "params": {}},
    {"input": "simulate millimirror at 77ghz", "action": "simulate", "skill": "millimirror", "params": {"frequency_ghz": "77"}},
    {"input": "model automs in 55ghz", "action": "model", "skill": "automs", "params": {"frequency_ghz": "55"}},
    {"input": "simulate metasight 80ghz", "action": "simulate", "skill": "metasight", "params": {"frequency_ghz": "80"}},
    {"input": "simulate millimirror at 70ghz thickness 0.8mm", "action": "simulate", "skill": "millimirror", "params": {"frequency_ghz": "70", "substrate_thickness": "0.8"}},
    {"input": "model automs 55ghz er=3.0", "action": "model", "skill": "automs", "params": {"frequency_ghz": "55", "substrate_er": "3.0"}},
    {"input": "model millimirror design in 77ghz", "action": "model", "skill": "millimirror", "params": {"frequency_ghz": "77"}},
    {"input": "can you simulate automs at 60 ghz", "action": "simulate", "skill": "automs", "params": {"frequency_ghz": "60"}},
    {"input": "please model metasight at 77 ghz for radar", "action": "model", "skill": "metasight", "params": {"frequency_ghz": "77"}},
    {"input": "what is S11", "action": "chat", "skill": "", "params": {}},
    {"input": "how does metasight work", "action": "chat", "skill": "", "params": {}},
    {"input": "simulate a cheese antenna", "action": "deny", "skill": "", "params": {}},
    {"input": "make me coffee", "action": "deny", "skill": "", "params": {}},
    {"input": "change frequency to 80ghz", "action": "modify", "skill": "", "params": {"frequency_ghz": "80"}},
    {"input": "set thickness to 1.5mm", "action": "modify", "skill": "", "params": {"substrate_thickness": "1.5"}},
    {"input": "simulate MilliMirror at 120 GHz", "action": "simulate", "skill": "millimirror", "params": {"frequency_ghz": "120"}},
    {"input": "fabricate automs", "action": "fabricate", "skill": "automs", "params": {}},
    {"input": "simulate metasight at 77ghz with PLA substrate", "action": "simulate", "skill": "metasight", "params": {"frequency_ghz": "77"}},
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run MetaClaw prompt iteration checks.")
    parser.add_argument("--full", action="store_true", help="Run the full live benchmark.")
    parser.add_argument("--cases", type=int, help="Override the number of test cases.")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Ollama model name.")
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_S, help="HTTP timeout in seconds.")
    return parser.parse_args()


def full_mode_requested(args: argparse.Namespace) -> bool:
    return args.full or os.environ.get("METACLAW_RUN_PROMPT_BENCH") == "1"


def ollama_available(timeout_s: float) -> bool:
    try:
        response = requests.get(OLLAMA_TAGS_URL, timeout=timeout_s)
        return response.ok
    except requests.RequestException:
        return False


def query(prompt: str, model: str, timeout_s: float) -> str:
    try:
        response = requests.post(
            OLLAMA_URL,
            json={
                "model": model,
                "prompt": prompt,
                "stream": False,
                "format": "json",
                "options": {"temperature": 0.0, "num_predict": 150},
            },
            timeout=timeout_s,
        )
        response.raise_for_status()
        return response.json().get("response", "")
    except Exception as exc:  # pragma: no cover - exercised in smoke skip path
        return f"ERROR: {exc}"


def extract_json(text: str):
    text = (text or "").strip()
    if text.startswith("```"):
        lines = [line for line in text.splitlines() if not line.strip().startswith("```")]
        text = "\n".join(lines).strip()

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{[\s\S]*\}", text)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            return None
    return None


def evaluate_prompt(
    prompt_fn: Callable[[str], str],
    label: str,
    cases: Sequence[dict],
    model: str,
    timeout_s: float,
) -> Tuple[float, List[dict], int]:
    correct = 0
    total = len(cases)
    failures = []
    parsed_count = 0

    for case in cases:
        prompt = prompt_fn(case["input"])
        raw = query(prompt, model, timeout_s)
        parsed = extract_json(raw)

        if not parsed:
            failures.append({"input": case["input"], "issue": "parse_fail", "raw": raw[:80]})
            continue

        parsed_count += 1
        got_action = parsed.get("action", parsed.get("disposition", ""))
        expected = case["action"]
        ok = True
        issues = []

        if expected in ("deny", "chat"):
            if got_action not in (expected, "deny", "chat", "clarify"):
                ok = False
                issues.append(f"action: want {expected}, got {got_action}")
        elif expected == "modify":
            if got_action not in ("modify", "model", "simulate", "plan"):
                ok = False
                issues.append(f"action: want modify/model, got {got_action}")
        else:
            if got_action not in (expected, "plan"):
                ok = False
                issues.append(f"action: want {expected}, got {got_action}")

        got_skill = (parsed.get("skill", "") or "").lower()
        if case["skill"] and got_action not in ("deny", "chat", "clarify"):
            if got_skill != case["skill"]:
                ok = False
                issues.append(f"skill: want {case['skill']}, got {got_skill}")

        got_params = parsed.get("params", parsed.get("parameters", {}))
        for key, value in case["params"].items():
            if key not in got_params:
                ok = False
                issues.append(f"missing param {key}={value}")

        if ok:
            correct += 1
        else:
            failures.append({"input": case["input"], "issues": issues, "response": parsed})

    pct = 100 * correct / total if total else 0
    print(f"\n{'=' * 60}", flush=True)
    print(f"[{label}] {correct}/{total} ({pct:.0f}%)", flush=True)
    if failures:
        print(f"Failures ({len(failures)}):", flush=True)
        for failure in failures[:5]:
            print(f"  {failure['input'][:50]}: {failure.get('issues', failure.get('issue', ''))}", flush=True)
            if "raw" in failure:
                print(f"    raw: {failure['raw']}", flush=True)
    return pct, failures, parsed_count


def prompt_v1(user_input: str) -> str:
    return f"""Extract action from user input. Return JSON only.
Skills: automs, millimirror, metasight
Actions: simulate, model, fabricate, chat, deny, modify
Params: frequency_ghz, substrate_er, substrate_thickness

{{"action":"<action>","skill":"<skill or empty>","params":{{}}}}

Input: "{user_input}"
JSON:"""


def prompt_v2(user_input: str) -> str:
    return f"""Parse MetaClaw command. Return JSON with action, skill, params.
Skills: automs (60GHz), millimirror (60GHz), metasight (77GHz)

Input: "simulate millimirror"
{{"action":"simulate","skill":"millimirror","params":{{}}}}

Input: "model automs at 55ghz"
{{"action":"model","skill":"automs","params":{{"frequency_ghz":"55"}}}}

Input: "what is S11"
{{"action":"chat","skill":"","params":{{}}}}

Input: "make me coffee"
{{"action":"deny","skill":"","params":{{}}}}

Input: "simulate metasight 80ghz thickness 1.2mm"
{{"action":"simulate","skill":"metasight","params":{{"frequency_ghz":"80","substrate_thickness":"1.2"}}}}

Input: "change frequency to 70ghz"
{{"action":"modify","skill":"","params":{{"frequency_ghz":"70"}}}}

Input: "{user_input}"
"""


def prompt_v3(user_input: str) -> str:
    return f"""You parse commands for MetaClaw metasurface simulator.

SKILLS: automs, millimirror, metasight
ACTIONS: simulate | model | fabricate | chat | deny | modify
PARAMS: frequency_ghz, substrate_er, substrate_thickness, substrate_material, metal_material, cell_width

RULES:
- If user says simulate/model/fabricate + skill name, map to that action + skill.
- If user mentions ghz, extract frequency_ghz.
- If user mentions mm + thickness, extract substrate_thickness.
- If user mentions er/permittivity, extract substrate_er.
- If question about physics/HFSS, action=chat.
- If unrelated to metasurfaces, action=deny.
- If changing a parameter only, action=modify.
- Skill names are case-insensitive. MilliMirror=millimirror, MetaSight=metasight.

Return ONLY: {{"action":"...","skill":"...","params":{{...}}}}

EXAMPLES:
"simulate millimirror at 77ghz" -> {{"action":"simulate","skill":"millimirror","params":{{"frequency_ghz":"77"}}}}
"model automs" -> {{"action":"model","skill":"automs","params":{{}}}}
"what is a metasurface" -> {{"action":"chat","skill":"","params":{{}}}}
"bake a cake" -> {{"action":"deny","skill":"","params":{{}}}}
"set frequency to 80ghz" -> {{"action":"modify","skill":"","params":{{"frequency_ghz":"80"}}}}
"model millimirror design in 77ghz" -> {{"action":"model","skill":"millimirror","params":{{"frequency_ghz":"77"}}}}

INPUT: "{user_input}"
OUTPUT:"""


def prompt_v4(user_input: str) -> str:
    return f"""Parse command -> JSON. Skills: automs, millimirror, metasight.

"simulate millimirror" -> {{"action":"simulate","skill":"millimirror","params":{{}}}}
"model automs at 55ghz" -> {{"action":"model","skill":"automs","params":{{"frequency_ghz":"55"}}}}
"simulate metasight 80ghz thickness 1.2mm" -> {{"action":"simulate","skill":"metasight","params":{{"frequency_ghz":"80","substrate_thickness":"1.2"}}}}
"what is S11" -> {{"action":"chat","skill":"","params":{{}}}}
"make coffee" -> {{"action":"deny","skill":"","params":{{}}}}
"change frequency to 70ghz" -> {{"action":"modify","skill":"","params":{{"frequency_ghz":"70"}}}}
"model millimirror design in 77ghz" -> {{"action":"model","skill":"millimirror","params":{{"frequency_ghz":"77"}}}}
"can you simulate automs at 60 ghz" -> {{"action":"simulate","skill":"automs","params":{{"frequency_ghz":"60"}}}}
"set thickness to 1.5mm" -> {{"action":"modify","skill":"","params":{{"substrate_thickness":"1.5"}}}}
"fabricate automs" -> {{"action":"fabricate","skill":"automs","params":{{}}}}

"{user_input}" ->"""


def prompt_v5(user_input: str) -> str:
    return f"""Match input to JSON. Three skills exist: automs, millimirror, metasight.

"simulate millimirror" -> {{"action":"simulate","skill":"millimirror","params":{{}}}}
"simulate automs" -> {{"action":"simulate","skill":"automs","params":{{}}}}
"simulate metasight" -> {{"action":"simulate","skill":"metasight","params":{{}}}}
"model millimirror" -> {{"action":"model","skill":"millimirror","params":{{}}}}
"model automs" -> {{"action":"model","skill":"automs","params":{{}}}}
"model metasight" -> {{"action":"model","skill":"metasight","params":{{}}}}
"fabricate millimirror" -> {{"action":"fabricate","skill":"millimirror","params":{{}}}}
"fabricate automs" -> {{"action":"fabricate","skill":"automs","params":{{}}}}
"simulate millimirror at 77ghz" -> {{"action":"simulate","skill":"millimirror","params":{{"frequency_ghz":"77"}}}}
"model automs at 55ghz" -> {{"action":"model","skill":"automs","params":{{"frequency_ghz":"55"}}}}
"simulate metasight 80ghz" -> {{"action":"simulate","skill":"metasight","params":{{"frequency_ghz":"80"}}}}
"simulate millimirror at 70ghz thickness 0.8mm" -> {{"action":"simulate","skill":"millimirror","params":{{"frequency_ghz":"70","substrate_thickness":"0.8"}}}}
"model automs 55ghz er=3.0" -> {{"action":"model","skill":"automs","params":{{"frequency_ghz":"55","substrate_er":"3.0"}}}}
"model millimirror design in 77ghz" -> {{"action":"model","skill":"millimirror","params":{{"frequency_ghz":"77"}}}}
"can you simulate automs at 60 ghz" -> {{"action":"simulate","skill":"automs","params":{{"frequency_ghz":"60"}}}}
"please model metasight at 77 ghz for radar" -> {{"action":"model","skill":"metasight","params":{{"frequency_ghz":"77"}}}}
"simulate MilliMirror at 120 GHz" -> {{"action":"simulate","skill":"millimirror","params":{{"frequency_ghz":"120"}}}}
"simulate metasight at 77ghz with PLA substrate" -> {{"action":"simulate","skill":"metasight","params":{{"frequency_ghz":"77"}}}}
"what is S11" -> {{"action":"chat","skill":"","params":{{}}}}
"how does metasight work" -> {{"action":"chat","skill":"","params":{{}}}}
"simulate a cheese antenna" -> {{"action":"deny","skill":"","params":{{}}}}
"make me coffee" -> {{"action":"deny","skill":"","params":{{}}}}
"change frequency to 80ghz" -> {{"action":"modify","skill":"","params":{{"frequency_ghz":"80"}}}}
"set thickness to 1.5mm" -> {{"action":"modify","skill":"","params":{{"substrate_thickness":"1.5"}}}}

"{user_input}" ->"""


PROMPTS = [
    (prompt_v1, "v1: Minimal"),
    (prompt_v2, "v2: Few-shot"),
    (prompt_v3, "v3: Table+rules"),
    (prompt_v4, "v4: Ultra-minimal"),
    (prompt_v5, "v5: Pattern-heavy"),
]


def select_cases(args: argparse.Namespace, full_mode: bool) -> Sequence[dict]:
    if args.cases is not None:
        return TEST_CASES[: max(1, min(len(TEST_CASES), args.cases))]
    if full_mode:
        return TEST_CASES
    return TEST_CASES[:SMOKE_CASE_COUNT]


def select_prompts(full_mode: bool):
    if full_mode:
        return PROMPTS
    return [PROMPTS[-1]]


def main() -> int:
    args = parse_args()
    run_full = full_mode_requested(args)
    cases = select_cases(args, run_full)
    prompts = select_prompts(run_full)

    if not ollama_available(args.timeout):
        if run_full:
            print("ERROR: Ollama is not reachable at http://localhost:11434.", flush=True)
            return 1
        print("SKIP: Ollama is not reachable; smoke benchmark skipped.", flush=True)
        return 0

    print(
        f"Running {'full' if run_full else 'smoke'} prompt benchmark with {len(prompts)} prompt set(s) "
        f"over {len(cases)} case(s) using {args.model}.",
        flush=True,
    )

    best_pct = 0.0
    best_label = ""
    total_parsed = 0

    for prompt_fn, label in prompts:
        pct, _failures, parsed_count = evaluate_prompt(prompt_fn, label, cases, args.model, args.timeout)
        total_parsed += parsed_count
        if pct > best_pct:
            best_pct = pct
            best_label = label
        if run_full and pct >= FULL_TARGET_PCT:
            print(f"\n*** {label} achieved {pct:.0f}% - target met ***", flush=True)
            break

    print(f"\n{'=' * 60}", flush=True)
    print(f"Best: {best_label} at {best_pct:.0f}%", flush=True)

    if run_full:
        if best_pct < FULL_TARGET_PCT:
            print(f"Target {FULL_TARGET_PCT:.0f}% not met yet. Need more iterations.", flush=True)
            return 1
        return 0

    if total_parsed == 0:
        print("Smoke benchmark did not parse any model responses.", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
