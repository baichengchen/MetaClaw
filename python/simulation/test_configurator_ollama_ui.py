"""Static dashboard guard; defaults behavior lives in runtime-setup.test.mjs.

See sites/metahz/tests/runtime-setup.test.mjs for the canonical default/provider
selection, discovery, save, and unsaved-choice preservation checks.
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path


TEMPLATE = Path(__file__).resolve().parent / "templates" / "configurator.html"


def test_configurator_compiles_and_uses_only_the_canonical_defaults_controller() -> None:
    node = shutil.which("node")
    assert node, "Node.js is required to verify configurator JavaScript."
    result = subprocess.run(
        [node, "-e", r"""
const fs = require('node:fs');
const assert = require('node:assert/strict');
const template = fs.readFileSync(process.argv[1], 'utf8');
const script = template.split('(function configurator() {')[1]?.split('</script>')[0];
assert(script, 'the actual configurator script must be present');
new Function('(function configurator() {' + script);
assert.match(template, /MetaClawRuntimeSetup\.mount\(/);
assert.equal((template.match(/id="runtime-defaults"/g) || []).length, 1);
assert.doesNotMatch(template, /OllamaPicker|useOllamaModel|id="ollama-(?:picker|model|use)"/);
assert.doesNotMatch(script, /\/api\/llm\/ollama\/models/,
  'the dashboard must not use the retired session-mutating selection endpoint');
""", str(TEMPLATE)],
        capture_output=True, text=True, timeout=15, check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
