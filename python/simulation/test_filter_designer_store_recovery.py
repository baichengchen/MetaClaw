import sqlite3

import pytest

from simulation.filter_designer_store import DesignerStoreError, FilterDesignerStore


def test_strict_yaml_numerical_seed_and_best_results_survive_recovery(tmp_path):
    store = FilterDesignerStore(tmp_path)
    store.save_run({
        "run_id": "run_seed_0", "prompt": "recover", "created_at": 1,
        "optimizer": {"mode": "ga", "seed": 0, "spent": 2},
        "candidates": [{"revision": "candidate-1", "score": 1.25}],
        "lineage": [{"iteration": 0, "design_revision": "candidate-1"}],
        "best_verified_revision": "candidate-1",
        "best_predicted_revision": "candidate-1",
    }, "alice")
    loaded = store.load_run("run_seed_0", "alice")
    assert loaded["optimizer"]["seed"] == 0
    assert type(loaded["optimizer"]["seed"]) is int
    assert loaded["best_verified_revision"] == "candidate-1"
    assert loaded["candidates"][0]["score"] == 1.25
    assert store.load_run("run_seed_0", "bob") is None


@pytest.mark.parametrize("seed", [True, 1.0, -1, 2**63])
def test_invalid_seed_scalars_fail_closed_before_persistence(tmp_path, seed):
    store = FilterDesignerStore(tmp_path)
    with pytest.raises(DesignerStoreError, match="seed"):
        store.save_run({"run_id": "bad_seed", "optimizer": {"seed": seed}}, "alice")
    assert not store.path.exists()


def test_interrupted_job_preserves_partial_result_but_never_crosses_owner(tmp_path):
    store = FilterDesignerStore(tmp_path)
    partial = {"optimizer": {"seed": 7}, "best_predicted_revision": "candidate-7"}
    store.save_job({"job_id": "0123456789abcdef", "owner": "alice", "state": "RUNNING",
                    "phase": "qualifying", "payload": {"seed": 7}, "result": partial,
                    "created_at": 1})
    recovered = store.load_job("0123456789abcdef", "alice")
    assert recovered["state"] == "FAILED"
    assert recovered["error"] == "interrupted by runtime restart"
    assert recovered["payload"]["seed"] == 7
    assert recovered["result"] == partial
    assert store.load_job("0123456789abcdef", "bob") is None
    again = FilterDesignerStore(tmp_path).load_job("0123456789abcdef", "alice")
    assert again["state"] == "FAILED" and again["result"] == partial


def test_semantically_invalid_recovered_seed_is_reported_not_silently_loaded(tmp_path):
    store = FilterDesignerStore(tmp_path)
    store.save_run({"run_id": "corrupt_seed", "optimizer": {"seed": 4}}, "alice")
    with sqlite3.connect(store.path) as database:
        payload = database.execute(
            "SELECT payload_yaml FROM designer_runs WHERE run_id='corrupt_seed'"
        ).fetchone()[0].decode("utf-8")
        database.execute(
            "UPDATE designer_runs SET payload_yaml=? WHERE run_id='corrupt_seed'",
            (payload.replace("seed: 4", "seed: 4.5").encode("utf-8"),),
        )
    with pytest.raises(DesignerStoreError, match="seed"):
        store.load_run("corrupt_seed", "alice")
