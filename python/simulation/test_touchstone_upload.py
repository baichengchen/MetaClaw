"""Viewer upload admission is separate from diagnostic parser evidence."""

from metaclaw_core import yaml_io

import pytest


def yaml_body(response):
    assert response.mimetype == "application/yaml"
    return yaml_io.loads(response.data)


@pytest.mark.parametrize("content, message", [
    ("INVALID prose-only file", "No numeric"),
    ("! comments only\n# GHz S RI R 50", "No numeric"),
    ("# GHz S RI R 50\n1 .2 0\n2 .3", "incomplete"),
    ("# GHz Z RI R 50\n1 50 0", "requires S parameters"),
    ("# GHz S OTHER R 50\n1 .2 0", "requires S parameters"),
    ("# GHz S RI R 50\nNaN .2 0", "Nonfinite numbers are not permitted"),
])
def test_upload_rejects_unrenderable_data(content, message):
    import app
    response = app.app.test_client().post('/api/touchstone', data=yaml_io.dumps({'content':content,'filename':'fixture.s1p'}), content_type="application/yaml")
    assert response.status_code == 422
    assert yaml_body(response)['success'] is False
    assert message in yaml_body(response)['error']
    assert 'result' not in yaml_body(response)


def test_valid_sampled_upload_preserves_values_and_lowest_frequency():
    import app
    content = '# GHz S RI R 50\n1 .5 0\n2 .3 0\n3 .1 0\n'
    response = app.app.test_client().post('/api/touchstone', data=yaml_io.dumps({'content':content,'filename':'fixture.s1p'}), content_type="application/yaml")
    assert response.status_code == 200
    result = yaml_body(response)['result']
    assert result['n_points'] == 3
    assert result['freq_ghz'] == [1,2,3]
    assert result['S11_real'] == [.5,.3,.1]
    assert result['summary']['resonance_freq_ghz'] == 3  # Compatibility field: sampled minimum, not resonance proof.
