"""Execute the shipped terminology DOM handlers with controlled API responses.

This is behavioral controller coverage, not layout or native solver evidence.
The fixture parses the real template and supplies browser DOM/event primitives;
it neither replaces the controller nor invokes its private implementation.
"""
import json
from html.parser import HTMLParser
from pathlib import Path
import shutil
import subprocess

import pytest


HERE = Path(__file__).resolve().parent


class _TemplateTree(HTMLParser):
    VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source", "track", "wbr"}

    def __init__(self, html):
        super().__init__(convert_charrefs=True)
        self.root = {"tag": "document", "attrs": {}, "children": []}
        self.stack = [self.root]
        self.feed(html)

    def handle_starttag(self, tag, attrs):
        node = {"tag": tag, "attrs": dict((key, value or "") for key, value in attrs), "children": []}
        self.stack[-1]["children"].append(node)
        if tag not in self.VOID:
            self.stack.append(node)

    def handle_startendtag(self, tag, attrs):
        self.handle_starttag(tag, attrs)
        if tag not in self.VOID:
            self.handle_endtag(tag)

    def handle_endtag(self, tag):
        for index in range(len(self.stack) - 1, 0, -1):
            if self.stack[index]["tag"] == tag:
                del self.stack[index:]
                break

    def handle_data(self, data):
        self.stack[-1]["children"].append(data)


CATALOG = {
    "success": True,
    "catalog": {
        "canonical_concept_count": 3, "solver_count": 3,
        "hierarchy": [{"id": "interface", "label": "Interfaces", "kind": "group", "children": [
            {"id": "interface.port.wave", "label": "Wave port", "kind": "term", "description": "Excites a guided electromagnetic mode.", "aliases": ["Modal port"]},
            {"id": "sensor.port_monitor", "label": "Port monitor", "kind": "term", "description": "Records mode-resolved waves at a port."},
            {"id": "result.s_parameter", "label": "Scattering parameters", "kind": "term", "description": "Complex ratios of outgoing and incident waves.", "aliases": ["S-parameters", "S11"]},
        ]}],
        "solvers": [
            {"id": "ansys_lumerical_fdtd", "name": "Lumerical FDTD", "terms": [
                {"canonical": "interface.port.wave", "native": "Port", "equivalence": "conditional"},
                {"canonical": "sensor.port_monitor", "native": "Port", "equivalence": "conditional"},
            ]},
            {"id": "hfss", "name": "HFSS", "terms": [
                {"canonical": "interface.port.wave", "native": "Wave Port", "native_path": "hfss.wave_port", "equivalence": "exact"},
                {"canonical": "result.s_parameter", "native": "S-parameter", "native_path": "post.get_solution_data", "equivalence": "exact"},
            ]},
            {"id": "comsol", "name": "COMSOL", "terms": [
                {"canonical": "interface.port.wave", "native": "Port", "equivalence": "exact"},
            ]},
        ],
    },
}


def run_ui(body):
    executable = shutil.which("node")
    assert executable, "Node.js is required for the terminology UI behavior tests"
    script = r"""
const assert = require('node:assert/strict'), fs = require('node:fs');
const root = process.argv[1];
const {boot, settle, response, deferred} = require(root + '/tests/fixtures/terminology-dom.cjs');
const Yaml = globalThis.MetaClawYaml;
const {tree, catalog} = JSON.parse(fs.readFileSync(0, 'utf8'));
const unhandled = [];
process.on('unhandledRejection', error => unhandled.push(String(error)));
const create = transport => boot(tree, root + '/static/terminology-library.js', request => {
  if (request.url.includes('/catalog')) return Promise.resolve(response(catalog));
  return transport(request);
});
const exact = (output = 'Port') => ({success: true, kind: 'term', result: {
  status: 'exact', canonical_id: 'interface.port.wave', output, selected_mapping: {}, losses: []
}});
(async () => {
""" + body + r"""
  await settle();
  assert.deepEqual(unhandled, [], 'UI event handlers must not leak rejected promises');
})().catch(error => { console.error(error); process.exitCode = 1; });
"""
    tree = _TemplateTree((HERE / "templates/terminology.html").read_text(encoding="utf-8")).root
    result = subprocess.run(
        [executable, "-e", script, str(HERE)],
        input=json.dumps({"tree": tree, "catalog": CATALOG}),
        capture_output=True, text=True, encoding="utf-8", timeout=20,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("field,mode,value", [("context", "term", "{invalid"), ("context", "term", "[]"), ("config", "config", "{invalid"), ("config", "config", "null")])
def test_invalid_yaml_stays_editable_and_never_sends_a_translation(field, mode, value):
    run_ui(r"""
  const ui = create(() => { throw new Error('Invalid input must not reach transport'); });
  await settle();
  const [id, mode, value] = """ + json.dumps([field, mode, value]) + r""";
  ui.mode(mode); ui.input(id, value);
  ui.emit(ui.field('translateForm'), 'submit');
  await settle();
  assert.equal(ui.requests.length, 1, 'Only the initial catalog request is allowed');
  assert.equal(ui.field(id).value, value, 'Keep invalid input available for correction');
  assert.match(ui.field('translateStatus').textContent, /invalid|object/i);
  assert.equal(ui.field('translateBtn').disabled, false);
  assert.equal(ui.field('verifyBtn').disabled, false);
  assert.equal(ui.field('resultActions').hidden, true);
""")


def test_ambiguity_choice_submits_explicit_meaning_and_preserves_options():
    run_ui(r"""
  const sent = [];
  const ui = create(request => {
    sent.push(request.body);
    return Promise.resolve(response(sent.length === 1 ? {
      success: false, kind: 'term', result: {status: 'ambiguous', candidates: [
        {id: 'interface.port.wave', label: 'Wave port', description: 'Guided excitation'},
        {id: 'sensor.port_monitor', label: 'Port monitor', description: 'Recorded waves'}
      ], losses: []}
    } : exact('Resolved wave port')));
  });
  await settle();
  ui.input('source', 'ansys_lumerical_fdtd', 'change');
  ui.input('target', 'canonical', 'change'); ui.input('term', 'Port');
  ui.input('sourceVersion', '2024 R2'); ui.input('targetVersion', '1.0');
  ui.input('representation', 'config', 'change');
  ui.field('strict').checked = false;
  ui.input('context', Yaml.serialize({physics: 'electromagnetics'}));
  ui.emit(ui.field('translateForm'), 'submit'); await settle();
  const choice = ui.field('translateOutput').querySelector('button[data-canonical-id="interface.port.wave"]');
  assert(choice, 'An ambiguous meaning must be an actionable, keyboard-focusable button');
  choice.click(); await settle();
  assert.equal(sent.length, 2);
  assert.deepEqual(sent[1], {...sent[0], context: {...sent[0].context, canonical_prefix: 'interface.port.wave'}});
  assert.match(ui.field('translateOutput').textContent, /Resolved wave port/);
""")


@pytest.mark.parametrize("operation", ["translation", "verification"])
def test_late_response_cannot_restore_a_result_after_request_inputs_change(operation):
    run_ui(r"""
  const pending = deferred();
  const ui = create(() => pending.promise); await settle();
  const operation = """ + json.dumps(operation) + r""";
  if (operation === 'translation') ui.emit(ui.field('translateForm'), 'submit');
  else ui.field('verifyBtn').click();
  await settle();
  assert.equal(ui.requests.length, 2);
  ui.input('term', 'Changed request while the server was working');
  pending.resolve(response(operation === 'translation' ? exact('OBSOLETE_TRANSLATION') : {
    success: true, coverage_ratio: 0.987, mapped_count: 987, total_source_representations: 1000,
    counts: {exact: 987}, marker: 'OBSOLETE_VERIFICATION'
  }));
  await settle();
  assert(!ui.field('translateOutput').textContent.includes('OBSOLETE_'), 'Old requests must not be rendered into the edited form');
  assert.equal(ui.field('resultActions').hidden, true, 'Changed inputs must not expose a stale copy/download action');
  assert.equal(ui.field('translateBtn').disabled, false);
  assert.equal(ui.field('verifyBtn').disabled, false);
""")


def test_a_superseded_response_cannot_overwrite_or_be_copied_in_place_of_the_latest_result():
    run_ui(r"""
  const first = deferred(), second = deferred(); let calls = 0;
  const ui = create(() => ++calls === 1 ? first.promise : second.promise);
  await settle();
  ui.emit(ui.field('translateForm'), 'submit'); await settle();
  ui.input('term', 'A newer term');
  ui.emit(ui.field('translateForm'), 'submit'); await settle();
  assert.equal(calls, 2, 'Editing the input must permit a fresh request');
  second.resolve(response(exact('CURRENT_TRANSLATION'))); await settle();
  first.resolve(response(exact('STALE_TRANSLATION'))); await settle();
  assert.match(ui.field('translateOutput').textContent, /CURRENT_TRANSLATION/);
  assert(!ui.field('translateOutput').textContent.includes('STALE_TRANSLATION'));
  ui.field('copyResult').click(); await settle();
  assert.equal(ui.copied.length, 1);
  assert.equal(Yaml.parse(ui.copied[0]).result.output, 'CURRENT_TRANSLATION');
""")


@pytest.mark.parametrize("failure", ["connection", "missing-catalog", "empty-catalog", "malformed-catalog", "invalid-yaml"])
def test_catalog_failure_settles_loading_state_and_retry_recovers_without_duplicate_choices(failure):
    run_ui(r"""
  let attempts = 0;
  const failure = """ + json.dumps(failure) + r""";
  const ui = boot(tree, root + '/static/terminology-library.js', request => {
    assert(request.url.includes('/catalog'));
    attempts++;
    if (attempts > 1) return Promise.resolve(response(catalog));
    if (failure === 'connection') return Promise.reject(new Error('Controlled connection failure'));
    if (failure === 'invalid-yaml') return Promise.resolve({ok: true, status: 200, text: async () => 'catalog: [unterminated'});
    const bad = failure === 'missing-catalog' ? {success: true} : failure === 'empty-catalog' ? {success: true, catalog: {}} : {success: true, catalog: {hierarchy: 'wrong type', solvers: []}};
    return Promise.resolve(response(bad));
  });
  await settle();
  assert.match(ui.field('catalogStatus').textContent, /unavailable|failed|could not/i);
  assert(!/loading/i.test(ui.field('searchStatus').textContent), 'Search must leave its loading placeholder after a rejected catalog');
  assert.equal(ui.field('retryCatalog').hidden, false);
  assert.equal(ui.field('translationFields').disabled, true);
  ui.field('retryCatalog').click(); await settle();
  assert.equal(attempts, 2);
  assert.equal(ui.field('retryCatalog').hidden, true);
  assert(!/unavailable|retry/i.test(ui.field('translateStatus').textContent), 'Recovery must clear the stale translation-unavailable message');
  assert.equal(ui.field('translationFields').disabled, false);
  assert.equal(ui.field('conceptList').querySelectorAll('button').length, 3);
  for (const id of ['category', 'vocabularyFilter']) {
    const values = ui.field(id).options.map(option => option.value);
    assert.equal(new Set(values).size, values.length, `${id} must not duplicate its All choice on retry`);
  }
  assert.equal(ui.field('source').value, 'hfss');
  assert.equal(ui.field('target').value, 'comsol');
""")


def test_lossy_http_success_remains_a_review_warning_with_visible_loss_details():
    run_ui(r"""
  const ui = create(() => Promise.resolve(response({success: true, kind: 'term', result: {
    status: 'lossy', canonical_id: 'interface.port.wave', output: 'Approximate port',
    losses: [{code: 'scope_reduced', message: 'Port normalization is not preserved.'}]
  }})));
  await settle(); ui.emit(ui.field('translateForm'), 'submit'); await settle();
  assert.match(ui.field('translateStatus').textContent, /review/i);
  assert.equal(ui.field('translateStatus').classList.contains('tl-status-success'), false, 'HTTP success cannot promote a lossy mapping to exact success');
  assert.equal(ui.field('translateStatus').classList.contains('tl-warning'), true);
  assert.match(ui.field('translateOutput').textContent, /Approximate port/);
  assert.match(ui.field('translateOutput').textContent, /Port normalization is not preserved/);
""")


def test_verification_validation_error_displays_the_error_without_fabricating_coverage():
    run_ui(r"""
  const ui = create(request => {
    assert(request.url.includes('/verify'));
    return Promise.resolve(response({success: false, error_code: 'unsupported_version', error: 'Source version 2099 is not registered.'}, 400));
  });
  await settle(); ui.input('sourceVersion', '2099'); ui.field('verifyBtn').click(); await settle();
  assert.match(ui.field('translateStatus').textContent, /failed|error/i);
  assert.match(ui.field('translateOutput').textContent, /Source version 2099 is not registered/);
  assert(!ui.field('translateOutput').textContent.includes('% mapped'), 'A rejected request has no measured vocabulary coverage');
  assert.equal(ui.field('translateBtn').disabled, false);
  assert.equal(ui.field('verifyBtn').disabled, false);
""")


def test_search_accepts_reordered_api_tokens_and_no_results_clears_selected_detail():
    run_ui(r"""
  const ui = create(() => { throw new Error('The complete catalog must support local search'); });
  await settle();
  assert.equal(ui.field('conceptList').querySelectorAll('[aria-current="true"]').length, 1, 'The first selected concept must also be marked selected');
  for (const [query, concept] of [
    ['port wave', 'interface.port.wave'], ['hfss.wave_port', 'interface.port.wave'],
    ['solution data post get', 'result.s_parameter'], ['S parameters', 'result.s_parameter']
  ]) {
    ui.input('searchInput', query); ui.tick(300); await settle();
    assert(ui.field('conceptList').querySelector(`[data-concept-id="${concept}"]`), `Expected ${concept} for ${query}`);
    if (query === 'port wave') assert.equal(ui.field('conceptList').querySelector('button').dataset.conceptId, 'interface.port.wave', 'Reordered exact label tokens must outrank incidental description matches');
  }
  ui.input('searchInput', 'not-a-registered-physics-concept'); ui.tick(300); await settle();
  assert.equal(ui.field('conceptList').querySelectorAll('button').length, 0);
  assert(!ui.field('conceptDetail').textContent.includes('result.s_parameter'), 'A zero-match search must not retain a previous concept detail');
  assert.match(ui.field('conceptDetail').textContent, /no|search|filter/i);
  ui.field('clearSearch').click(); await settle();
  assert.equal(ui.field('conceptList').querySelectorAll('button').length, 3);
  assert.equal(ui.field('conceptList').querySelectorAll('[aria-current="true"]').length, 1);
""")
