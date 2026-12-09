from __future__ import annotations

from metaclaw_core import yaml_io

import pytest

from simulation.modules.engine_ids import (
    ENGINE_IDS_PATH,
    EngineIdsError,
    REGISTERED_ENGINE_IDS,
    load_registered_engine_ids,
)


def test_checked_in_engine_registry_loads_all_registered_ids() -> None:
    assert load_registered_engine_ids(ENGINE_IDS_PATH) == REGISTERED_ENGINE_IDS
    assert "hfss" in REGISTERED_ENGINE_IDS
    assert "tmm" in REGISTERED_ENGINE_IDS


@pytest.mark.parametrize(
    "engines",
    [[], ["hfss", "hfss"], ["hfss", "HFSS"], ["hfss", "vendor-typo"]],
)
def test_engine_registry_rejects_empty_duplicate_or_noncanonical_ids(
    tmp_path, engines
) -> None:
    path = tmp_path / "engine_ids.yaml"
    path.write_text(
        yaml_io.dumps(
            {
                "schema": "metaclaw.simulation-engine-ids/1.0",
                "engines": engines,
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(EngineIdsError):
        load_registered_engine_ids(path)
