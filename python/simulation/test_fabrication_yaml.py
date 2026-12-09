import sys
import pytest
from metaclaw_core import yaml_io
from simulation.modules.fabrication_manager import (
    _render_bambu_argv_template, BambuCommandConfigurationError, FabricationManager,
)


def test_owned_argv_yaml_preserves_literal_arguments_and_rejects_nonstrings():
    key = 'BAMBU_PRINT_COMMAND_TEMPLATE'
    value = yaml_io.dumps([sys.executable, 'print', '--file', '{file}'])
    result = _render_bambu_argv_template(key, {'file': 'a & b.stl'}, environ={key: value})
    assert result[1:] == ['print', '--file', 'a & b.stl']
    for bad in ('shell && command', '- a\n- 3', '- a\n- &anchor b'):
        with pytest.raises(BambuCommandConfigurationError):
            _render_bambu_argv_template(key, {}, environ={key: bad})


def test_external_printer_json_envelope_is_consumed_as_typed_data_without_commands():
    manager = FabricationManager()
    assert manager._parse_printer_output('{"devices":[{"id":"fixture","name":"λ printer","status":"idle"}]}') == [
        {'id': 'fixture', 'name': 'λ printer', 'status': 'idle'}]
