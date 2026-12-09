"""Migration preserves immutable original revisions and exports framed YAML."""
import sqlite3

import pytest

from metaclaw_core.ado.persistence import ArtifactStore, decode
from metaclaw_core import external_json
from metaclaw_core.yaml_io import load_all


def test_original_flow_revision_remains_unchanged_after_yaml_update_and_export(tmp_path):
    store = ArtifactStore(tmp_path / 'store')
    original = '{"id":"run_old","revision":1,"updated_at":"old","status":"PAUSED"}'
    with store.connection() as db:
        db.execute('INSERT INTO entities VALUES(?,?,?,?)', ('run_old', 'run', 1, original))
        db.execute('INSERT INTO revisions VALUES(?,?,?)', ('run_old', 1, original))
        db.execute('INSERT INTO events(id,revision,at,operation,document) VALUES(?,?,?,?,?)', ('run_old', 1, 'old', 'CREATE', original))
    saved = store.save('run', {**store.get('run_old'), 'status': 'COMPLETE'}, 1, 'FINISH')
    with store.connection() as db:
        assert db.execute('SELECT document FROM revisions WHERE revision=1').fetchone()[0] == original
        assert db.execute('SELECT document FROM events WHERE revision=1').fetchone()[0] == original
        assert db.execute('SELECT document FROM entities').fetchone()[0].startswith('id: run_old\n')
    destination = store.export_directory('run_old', tmp_path / 'export')
    assert decode((destination / 'state.yaml').read_text(encoding='utf-8')) == saved
    events = load_all((destination / 'events.yaml').read_text(encoding='utf-8'))
    assert [event['revision'] for event in events] == [1, 2]
    assert store.replay('run_old')['solver_calls'] == 0


def test_required_external_codec_rejects_ambiguity_and_preserves_vendor_json():
    body = {'model': 'test-only', 'stream': False, 'messages': [{'content': 'x: 1\n'}]}
    text = external_json.dumps(body)
    assert text.startswith('{') and external_json.loads(text) == body
    for malformed in ('{"x":1,"x":2}', '{"x":NaN}', '{"x":1e999}', 'x: 1'):
        with pytest.raises(ValueError):
            external_json.loads(malformed)
