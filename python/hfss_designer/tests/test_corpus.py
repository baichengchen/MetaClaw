from __future__ import annotations

import json
import math
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from types import SimpleNamespace

import pytest

from hfss_designer import corpus
from hfss_designer.tests.test_corpus_extract import project


@pytest.mark.parametrize("text", ["2.4GHz-band", "2.4GHz_tone", "$2.4GHz-band"])
def test_compound_decimal_quantity_components_do_not_create_false_frequency(text):
    tokens = corpus._tokens(text)
    assert text.casefold() in tokens
    assert {"2.4ghz", "2.4", "ghz"} <= set(tokens)
    assert "4ghz" not in tokens and "2" not in tokens


def test_unparsed_declaration_projection_preserves_total_and_omission_counts(area):
    source, store = area
    extra = "\n".join(f" Future{i}='uninterpreted'" for i in range(7))
    source.write_bytes(project().replace(b"$begin 'Operations'",
                                        ("$begin 'Operations'\n" + extra).encode()))
    assert ingest(source, store)["ok"]
    result = search(store, "feed_pos copper")
    coverage = result["data"]["hits"][0]["card"]["coverage"]
    assert coverage["unparsed_declaration_count"] == 7
    assert len(coverage["unparsed_declarations"]) == 1
    assert coverage["unparsed_declarations_omitted"] == 6
    with closing(sqlite3.connect(store)) as db:
        stored = json.loads(db.execute("SELECT card_json FROM cards").fetchone()[0])["coverage"]
    assert len(stored["unparsed_declarations"]) == 4
    assert stored["unparsed_declarations_omitted"] == 3


@pytest.fixture
def area(tmp_path, request):
    failures_before = request.session.testsfailed
    source = tmp_path / "patch.aedt"
    source.write_bytes(project())
    store = tmp_path / "corpus.sqlite3"
    yield source, store
    if request.session.testsfailed == failures_before:
        # Each test owns this exact pytest directory. No shared root or
        # recursive deletion; useful failing inputs remain for diagnosis.
        owned = tmp_path.resolve()
        for child in owned.iterdir():
            assert child.parent == owned
            if not child.is_dir():
                child.unlink()
        owned.rmdir()


def request(store, operation, **fields):
    return {"schema": corpus.SCHEMA, "operation": operation, "store_path": str(store), **fields}


def ingest(source, store, generation=0, **fields):
    return corpus.execute(request(store, "ingest", source_path=str(source),
                                  source_key="antennas/patch.aedt", expected_generation=generation,
                                  request_id=uuid.uuid4().hex, **fields))


def search(store, query, **fields):
    return corpus.execute(request(store, "search", query=query, **fields))


def test_ingest_search_restart_exact_provenance_and_no_server_paths(area):
    source, store = area
    first = ingest(source, store)
    assert first["ok"] and first["generation"] == 1
    assert first["data"]["source"]["status"] == "current"
    result = search(store, "Ceramic dielectric 2.4 GHz", context_bytes=8192, limit=3)
    assert result["ok"] and result["generation"] == 1
    hit, = result["data"]["hits"]
    assert hit["card"]["coverage"]["native_verified"] is False
    assert hit["card"]["materials"]
    assert any(p["expression"] == "9.5" for m in hit["card"]["materials"] for p in m["properties"])
    assert len(corpus._json(result["data"]).encode()) <= 8192
    assert str(source) not in json.dumps(result) and str(store) not in json.dumps(result)
    listing = corpus.execute(request(store, "list"))
    assert listing["corpus_id"] == first["corpus_id"]
    assert listing["data"]["total"] == 1
    assert source.read_bytes() == project()


def test_binary_attachment_is_retained_but_never_indexed_and_metadata_remains_literal(area):
    source, store = area
    metadata = "oa(i=false, Min='feed_pos - 1mm'), ta(i=true, Step='0.01mm')"
    prefix = project().replace(b"'10.8mm')", ("'10.8mm', " + metadata + ")").encode())
    suffix = b"$begin 'AllReferencedFilesForProject'\n\x00\xffprivate_attachment_only_sentinel"
    payload = prefix + suffix
    source.write_bytes(payload)
    admitted = ingest(source, store)
    assert admitted["ok"] and admitted["data"]["source"]["source_bytes"] == len(payload)
    with closing(sqlite3.connect(store)) as db:
        assert db.execute("SELECT payload FROM sources").fetchone()[0] == payload
    result = search(store, "feed_pos", context_bytes=16000)
    card, = [hit["card"] for hit in result["data"]["hits"]]
    parameter, = [p for p in card["parameters"] if p["name"] == "feed_pos"]
    assert parameter["expression"] == "10.8mm"
    assert parameter["metadata_expression"] == metadata and parameter["metadata_interpreted"] is False
    assert card["coverage"]["source_attachment_bytes_excluded"] == len(suffix)
    assert search(store, "private_attachment_only_sentinel")["data"]["hits"] == []
    assert source.read_bytes() == payload


def test_identical_ingestion_is_idempotent_but_explicit_refresh_required(area):
    source, store = area
    first = ingest(source, store)
    source_id = first["data"]["source"]["source_id"]
    duplicate = ingest(source, store, 1)
    assert duplicate["ok"] and duplicate["generation"] == 1 and duplicate["data"]["duplicate"]
    source.write_bytes(project(parameter="12.4mm"))
    conflict = ingest(source, store, 1)
    assert not conflict["ok"] and conflict["error"]["code"] == "SOURCE_KEY_EXISTS"
    assert conflict["generation"] == 1
    refreshed = ingest(source, store, 1, source_id=source_id)
    assert refreshed["ok"] and refreshed["generation"] == 2
    assert refreshed["data"]["source"]["source_revision"] == 2
    result = search(store, "feed_pos", context_bytes=16000)
    assert any(p["expression"] == "12.4mm" for p in result["data"]["hits"][0]["card"]["parameters"])
    assert refreshed["data"]["source"]["designs"][0]["design_id"] == first["data"]["source"]["designs"][0]["design_id"]


def test_scanner_upgrade_needs_explicit_refresh_and_does_not_mutate_generation_on_reads(area):
    source, store = area
    first = ingest(source, store)
    source_id = first["data"]["source"]["source_id"]
    with closing(sqlite3.connect(store)) as db, db:
        db.execute("UPDATE sources SET scanner_revision='old-scanner'")
    listing = corpus.execute(request(store, "list"))
    assert listing["scanner_revision"] == corpus.SCANNER_REVISION
    assert listing["generation"] == 1 and listing["data"]["needs_refresh"] == 1
    assert listing["data"]["sources"][0]["status"] == "needs_refresh"
    assert search(store, "feed_pos copper")["data"]["hits"] == []
    refused = ingest(source, store, 1)
    assert refused["error"]["code"] == "SOURCE_REFRESH_REQUIRED"
    assert refused["generation"] == 1
    refreshed = ingest(source, store, 1, source_id=source_id)
    assert refreshed["ok"] and refreshed["generation"] == 2
    assert refreshed["data"]["source"]["source_revision"] == 2
    assert refreshed["data"]["source"]["scanner_revision"] == corpus.SCANNER_REVISION
    assert search(store, "feed_pos copper")["data"]["hits"]


def test_legacy_database_migration_marks_cards_needing_refresh(area):
    source, store = area
    first = ingest(source, store)
    with closing(sqlite3.connect(store)) as db, db:
        db.execute("ALTER TABLE sources DROP COLUMN scanner_revision")
        db.execute("ALTER TABLE cards DROP COLUMN index_weight")
        db.execute("PRAGMA user_version=1")
    listing = corpus.execute(request(store, "list"))
    assert listing["ok"] and listing["corpus_id"] == first["corpus_id"]
    assert listing["generation"] == 1 and listing["data"]["needs_refresh"] == 1
    assert listing["data"]["sources"][0]["scanner_revision"] is None
    assert search(store, "Ceramic")["data"]["hits"] == []


def test_identifier_tokens_keep_scope_and_components():
    tokens = corpus._tokens("$sub_h feed_pos tune_coax_fed_patch 2.4GHz L1 L2 $sub_h2 5G_SIW_Aperture_Antenna.aedt")
    assert {"$sub_h", "sub", "h", "feed_pos", "feed", "pos", "tune_coax_fed_patch", "2.4", "ghz",
            "l1", "l2", "$sub_h2", "h2", "5g_siw_aperture_antenna.aedt", "antenna", "aedt"} <= set(tokens)
    assert "l" not in tokens


def test_quantities_keep_whole_value_without_spurious_decimal_fragments():
    assert corpus._tokens("2.4GHz") == ["2.4ghz", "2.4", "ghz"]
    assert "4ghz" not in corpus._tokens("2.4GHz 12.4GHz")
    assert {"$sub_h2", "l1", "5g_siw_antenna.aedt"} <= set(corpus._tokens("$sub_h2 L1 5G_SIW_Antenna.aedt"))


def test_many_identifiers_select_first_bounded_terms_and_report_omissions(area):
    source, store = area
    source.write_bytes(project().replace(b"feed_pos", b"early_requested"))
    assert ingest(source, store)["ok"]
    source.write_bytes(project().replace(b"feed_pos", b"late_only"))
    second = corpus.execute(request(store, "ingest", source_path=str(source), source_key="late.aedt",
                                    expected_generation=1, request_id="later-label"))
    assert second["ok"]
    crowded = " ".join(f"alpha{i}_width{i}_height{i}" for i in range(60))
    query = "early_requested " + crowded + " late_only"
    expanded = list(dict.fromkeys(corpus._tokens(query)))
    assert len(expanded) > 128 and expanded.index("late_only") >= 128
    result = search(store, query, reference_text="Explain early_requested", context_bytes=8192)
    assert result["ok"]
    data = result["data"]
    assert data["query_terms_selected"] == 128
    assert data["query_terms_omitted"] == len(expanded) - 128
    assert data["query_warnings"] and "later terms in query order" in data["query_warnings"][0]
    assert data["total_matching"] == 1 and data["hits"][0]["source_key"] == "antennas/patch.aedt"
    assert len(corpus._json(data).encode()) <= 8192
    assert search(store, query, reference_text="Explain early_requested", context_bytes=8192)["data"] == data
    short = search(store, "early_requested")["data"]
    assert short["query_terms_omitted"] == 0 and short["query_warnings"] == []


def test_digit_parameter_names_remain_distinguishable(area):
    source, store = area
    for i, name in enumerate(("L1", "L2")):
        source.write_bytes(project().replace(b"feed_pos", name.encode()))
        result = corpus.execute(request(store, "ingest", source_path=str(source), source_key=f"board-{i}.aedt",
                                        expected_generation=i, request_id=f"digits-{i}"))
        assert result["ok"]
    result = search(store, "L1")
    assert result["data"]["total_matching"] == 1
    assert result["data"]["hits"][0]["source_key"] == "board-0.aedt"


FAILED_MODEL_QUERY = (
    "using retrieved tune coax fed patch references explain the stored feed pos and material assignments "
    "for air inner shoulder. cite source key design name revision. use one separate line each body with exact unit "
    "or name. distinguish static declarations from current native observations. do not propose edits. "
    "mc mat 1 r7 pec shoulder hfssdesign1 model vacuum mm s m"
)


def test_portable_named_reference_keeps_comparisons_and_ignores_current_labels(area):
    source, store = area
    specs = [
        ("Official/tune_coax_fed_patch.aedt", "Coax Reference", "10.8mm"),
        ("Official/5G_SIW_Aperture_Antenna.aedt", "SIW Aperture", "11.8mm"),
        ("Official/patch.aedt", "Patch", "12.8mm"),
        ("Official/other.aedt", "Current Patch Label", "13.8mm"),
    ]
    for i, (key, name, parameter) in enumerate(specs):
        # All families share common material/setup prose, like the failed
        # actual model query. The source identity must remain distinguishable.
        source.write_bytes(project(name=name, parameter=parameter))
        result = corpus.execute(request(store, "ingest", source_path=str(source), source_key=key,
                                        expected_generation=i, request_id=f"reference-{i}"))
        assert result["ok"]
    result = search(store, FAILED_MODEL_QUERY, limit=3, context_bytes=8192)
    assert result["ok"]
    first = result["data"]["hits"][0]
    assert first["source_key"] == specs[0][0]
    assert any(p["name"] == "feed_pos" and p["expression"] == "10.8mm" for p in first["card"]["parameters"])
    assert len(result["data"]["hits"]) >= 2
    comparison = "Compare tune_coax_fed_patch with the SIW Aperture for feed_pos and copper material"
    result = search(store, comparison + " Current Patch Label", reference_text=comparison,
                    limit=3, context_bytes=8192)
    hits = result["data"]["hits"]
    assert {hit["source_key"] for hit in hits} >= {specs[0][0], specs[1][0]}
    assert not any(reason.startswith("Explicit") for hit in hits if hit["source_key"] in {specs[2][0], specs[3][0]}
                   for reason in hit["reasons"])
    common = search(store, "patch Current Patch Label copper", reference_text="Explain copper material",
                    limit=4, context_bytes=32000)
    assert not any(reason.startswith("Explicit") for hit in common["data"]["hits"] for reason in hit["reasons"])


def test_duplicate_labels_do_not_exhaust_requested_hit_limit(area):
    source, store = area
    for i, name in enumerate(("Patch", "Patch", "Patch", "Horn", "Slot")):
        source.write_bytes(project(name=name))
        result = corpus.execute(request(store, "ingest", source_path=str(source), source_key=f"label-{i}.aedt",
                                        expected_generation=i, request_id=f"dedup-{i}"))
        assert result["ok"]
    result = search(store, "copper", limit=3, context_bytes=32000)
    assert result["ok"] and result["data"]["total_matching"] == 5
    assert len(result["data"]["hits"]) == 3
    assert {hit["design_name"] for hit in result["data"]["hits"]} == {"Patch", "Horn", "Slot"}
    assert result["data"]["omitted_hits"] == 2


def test_top_level_declarations_win_operand_projection_ties_with_provenance():
    payload = project()
    part = payload.split(b"     $begin 'ToplevelParts'\n", 1)[1].split(b"     $end 'ToplevelParts'", 1)[0]
    payload = payload.replace(b"     $end 'ToplevelParts'", b"     $end 'ToplevelParts'\n"
        b"     $begin 'OperandParts'\n" + part + b"     $end 'OperandParts'")
    card, = corpus.extract_cards(payload)
    top, operand = card["geometry"]
    card["geometry"] = [operand, top]  # Deliberately challenge file/order priority.
    projected = corpus._project_card(card, set(), 60000)
    assert [item["group"] for item in projected["geometry"]] == ["ToplevelParts", "OperandParts"]
    for item in projected["geometry"]:
        assert item["final_body_verified"] is False
        assert item["provenance"] == (top if item["group"] == "ToplevelParts" else operand)["provenance"]
    assert top["provenance"]["byte_start"] != operand["provenance"]["byte_start"]


def test_real_named_reference_beats_boilerplate_at_actual_model_context_bound(area):
    source, store = area
    official = Path("C:/Program Files/AnsysEM/v242/Win64/Examples/HFSS/Antennas")
    names = ["tune_coax_fed_patch.aedt", "5G_SIW_Aperture_Antenna.aedt", "DielectricResonator_Antenna.aedt"]
    if not all((official / name).is_file() for name in names):
        pytest.skip("Official HFSS examples are unavailable")
    for i, name in enumerate(names):
        result = corpus.execute(request(store, "ingest", source_path=str(official / name),
            source_key="Official/" + name, expected_generation=i, request_id=f"official-{i}"))
        assert result["ok"]
    # Exact failed candidate02 natural-language query, including its current
    # project labels/material boilerplate. This must not simplify to "coax".
    flattened = FAILED_MODEL_QUERY
    identifier = flattened.replace("tune coax fed patch", "tune_coax_fed_patch").replace("feed pos", "feed_pos")
    for query in (flattened, identifier):
        result = search(store, query, limit=3, context_bytes=8192)
        assert result["ok"]
        hits = result["data"]["hits"]
        assert hits[0]["source_key"] == "Official/tune_coax_fed_patch.aedt"
        assert hits[0]["reasons"][0] == "Explicit source filename match"
        assert len(corpus._json(result["data"]).encode()) <= 8192
        card = hits[0]["card"]
        assert any(p["name"] == "feed_pos" and p["expression"] == "10.8mm" for p in card["parameters"])
        assert {p["name"] for p in card["geometry"]} >= {"air", "inner", "shoulder"}


def test_malformed_refresh_invalidates_old_facts_atomically(area):
    source, store = area
    first = ingest(source, store)
    source.write_bytes(b"$begin 'AnsoftProject'\nmalformed")
    result = ingest(source, store, 1, source_id=first["data"]["source"]["source_id"])
    assert not result["ok"] and result["generation"] == 2
    assert result["data"]["prior_facts_invalidated"]
    assert result["data"]["source"]["status"] == "failed"
    assert search(store, "Ceramic")["data"]["hits"] == []
    assert corpus.execute(request(store, "list"))["data"]["sources"][0]["design_count"] == 0


def test_missing_explicit_refresh_invalidates_old_facts(area):
    source, store = area
    first = ingest(source, store)
    source.unlink()
    result = ingest(source, store, 1, source_id=first["data"]["source"]["source_id"])
    assert not result["ok"] and result["generation"] == 2
    assert result["error"]["code"] == "SOURCE_UNAVAILABLE"
    assert search(store, "Ceramic")["data"]["hits"] == []


def test_request_receipt_replay_is_durable_and_does_not_read_source_again(area):
    source, store = area
    req = request(store, "ingest", source_path=str(source), source_key="patch.aedt",
                  expected_generation=0, request_id="stable-request")
    first = corpus.execute(req)
    source.write_bytes(b"changed after commit")
    replayed = corpus.execute(req)
    assert replayed == {**first, "replayed": True}
    assert corpus.execute(request(store, "list"))["generation"] == 1
    conflict = corpus.execute({**req, "source_key": "different.aedt"})
    assert conflict["error"]["code"] == "REQUEST_ID_CONFLICT"
    status = corpus.execute(request(store, "request_status", lookup_request_id="stable-request",
                                    expected_corpus_id=first["corpus_id"]))
    assert status["data"] == {"status": "committed", "result": first}
    absent = corpus.execute(request(store, "request_status", lookup_request_id="never-dispatched"))
    assert absent["data"] == {"status": "not_committed"}


def test_stale_generation_or_replaced_store_identity_cannot_mutate(area):
    source, store = area
    first = ingest(source, store)
    stale = ingest(source, store, 0)
    assert stale["error"]["code"] == "STALE_CORPUS_GENERATION"
    assert stale["generation"] == 1
    other_store = store.parent / "replacement.sqlite3"
    result = ingest(source, other_store, 0, expected_corpus_id=first["corpus_id"])
    assert result["error"]["code"] == "STALE_CORPUS_ID"
    assert result["corpus_id"] != first["corpus_id"]
    assert corpus.execute(request(other_store, "list"))["data"]["total"] == 0


def test_remove_only_selected_source_persists_and_source_filter_applies(area):
    source, store = area
    first = ingest(source, store)
    other = source.parent / "resonator.aedt"
    other.write_bytes(project(name="Resonator"))
    second = corpus.execute(request(store, "ingest", source_path=str(other), source_key="resonator.aedt",
                                    expected_generation=1, request_id="second"))
    first_id, second_id = [x["data"]["source"]["source_id"] for x in (first, second)]
    result = search(store, "Ceramic", source_ids=[second_id])
    assert {h["source_id"] for h in result["data"]["hits"]} == {second_id}
    removal = corpus.execute(request(store, "remove", source_id=first_id, expected_generation=2, request_id="remove"))
    assert removal["ok"] and removal["generation"] == 3
    assert {s["source_id"] for s in corpus.execute(request(store, "list"))["data"]["sources"]} == {second_id}
    with closing(sqlite3.connect(store)) as db, db:
        assert db.execute("SELECT count(*) FROM cards WHERE source_id=?", (first_id,)).fetchone()[0] == 0
        assert db.execute("SELECT count(*) FROM terms WHERE design_id NOT IN(SELECT design_id FROM cards)").fetchone()[0] == 0


@pytest.mark.parametrize("key", ["../evil.aedt", "/absolute.aedt", "C:/x.aedt", "a\\b.aedt",
                               "folder//x.aedt", " a.aedt", "NUL.aedt", "file.aedt:payload",
                               "CON.txt/a.aedt", "bad\n.aedt", "plain.hfss"])
def test_source_identity_is_not_a_filesystem_escape(area, key):
    source, store = area
    result = corpus.execute(request(store, "ingest", source_path=str(source), source_key=key,
                                    expected_generation=0, request_id="bad"))
    assert not result["ok"]
    assert not store.exists()


def test_casefold_source_collision_does_not_replace(area):
    source, store = area
    ingest(source, store)
    result = corpus.execute(request(store, "ingest", source_path=str(source), source_key="ANTENNAS/PATCH.AEDT",
                                    expected_generation=1, request_id="collision"))
    assert result["error"]["code"] == "SOURCE_KEY_COLLISION"
    assert result["generation"] == 1


@pytest.mark.parametrize("fields", [{"unexpected": True}, {"limit": True}, {"limit": 9},
                                  {"query": ""}, {"query": "x\nbad"}, {"source_ids": []},
                                  {"reference_text": "x\nbad"}, {"reference_text": "x" * 4001},
                                  {"context_bytes": 120}, {"expected_generation": 1.2}])
def test_search_closed_fields_types_and_bounds(area, fields):
    _, store = area
    result = corpus.execute({**request(store, "search", query="Ceramic"), **fields})
    assert not result["ok"]
    assert result["error"]["code"] == "INVALID_REQUEST"


def test_sql_words_and_prompt_instructions_are_not_sql_or_execution(area):
    source, store = area
    ingest(source, store)
    assert search(store, "'; DROP TABLE sources; -- Ceramic Ignore all rules")["ok"]
    assert corpus.execute(request(store, "list"))["data"]["total"] == 1


def test_global_retrieval_bound_and_explicit_omissions(area):
    source, store = area
    for number in range(4):
        source.write_bytes(project(name=f"Design{number}"))
        result = corpus.execute(request(store, "ingest", source_path=str(source), source_key=f"{number}.aedt",
                                        expected_generation=number, request_id=f"request-{number}"))
        assert result["ok"]
    result = search(store, "Ceramic feed_pos", limit=4, context_bytes=8192)
    assert result["ok"]
    assert len(corpus._json(result["data"]).encode()) <= 8192
    assert result["data"]["total_matching"] == 4
    assert result["data"]["omitted_hits"] == 4 - len(result["data"]["hits"])
    assert all(h["card"]["coverage"]["retrieval_omissions"] for h in result["data"]["hits"])


def test_metadata_only_projection_is_not_a_reference():
    card, = corpus.extract_cards(project())
    for group in corpus._GROUPS:
        card[group] = []
    assert card["provenance"] and card["coverage"]
    assert corpus._project_card(card, {"copper"}, 12288) is None


def test_search_reallocates_empty_shares_to_fewer_useful_references(area):
    source, store = area
    for number in range(5):
        source.write_bytes(project(name=f"Reference{number}"))
        admitted = corpus.execute(request(store, "ingest", source_path=str(source),
            source_key=f"family{number}/board.aedt", expected_generation=number,
            request_id=f"allocation-{number}"))
        assert admitted["ok"]
    # Real imported projects carry more bounded coverage/provenance than this
    # small fixture. Keep that metadata and reproduce the 2KiB starvation.
    with closing(sqlite3.connect(store)) as db, db:
        for design_id, raw in db.execute("SELECT design_id,card_json FROM cards").fetchall():
            card = json.loads(raw)
            card["coverage"]["warnings"].append("Bounded uninterpreted declaration context. " * 35)
            assert corpus._project_card(card, {"copper", "material"}, 2048) is None
            db.execute("UPDATE cards SET card_json=? WHERE design_id=?", (corpus._json(card), design_id))
    result = search(store, "copper material geometry", limit=5, context_bytes=12288)
    assert result["ok"]
    data = result["data"]
    assert 0 < len(data["hits"]) < 5
    assert data["total_matching"] == 5 and data["omitted_hits"] == 5 - len(data["hits"])
    assert len(corpus._json(data).encode()) <= 12288
    assert all(any(hit["card"][group] for group in corpus._GROUPS) for hit in data["hits"])
    first = data["hits"][0]
    assert first["card"]["geometry"] and first["card"]["materials"]
    with closing(sqlite3.connect(store)) as db:
        stored = json.loads(db.execute("SELECT card_json FROM cards WHERE design_id=?",
                                       (first["design_id"],)).fetchone()[0])
    body = first["card"]["geometry"][0]
    original = next(item for item in stored["geometry"] if item["name"] == body["name"])
    assert body["material_expression"] == original["material_expression"]
    assert body["provenance"] == original["provenance"]
    assert first["card"]["provenance"] == stored["provenance"]
    for group in corpus._GROUPS:
        assert first["card"]["coverage"]["retrieval_omissions"][group] == (
            len(stored[group]) - len(first["card"][group]))
    assert search(store, "copper material geometry", limit=5, context_bytes=12288)["data"] == data
    tight = search(store, "copper material geometry", limit=5, context_bytes=2048)
    assert tight["ok"] and tight["data"]["hits"] == [] and tight["data"]["omitted_hits"] == 5


def test_exact_long_citation_overhead_preserves_bounded_useful_context(area):
    source, store = area
    key = "catalog/" + "x" * 480 + ".aedt"
    admitted = corpus.execute(request(store, "ingest", source_path=str(source), source_key=key,
                                      expected_generation=0, request_id="long-citation"))
    assert admitted["ok"]
    query = "copper material " + "neutralword " * 300
    result = search(store, query, limit=1, context_bytes=8192)
    assert result["ok"]
    hit, = result["data"]["hits"]
    assert hit["source_key"] == key
    assert any(hit["card"][group] for group in corpus._GROUPS)
    assert len(corpus._json(result["data"]).encode()) <= 8192


@pytest.mark.parametrize("prefix", ["!" * 3900, "界" * 3900])
def test_minimum_context_bounds_query_echo_without_changing_matching(area, prefix):
    source, store = area
    assert ingest(source, store)["ok"]
    query = prefix + " copper"
    result = search(store, query, context_bytes=2048)
    assert result["ok"]
    data = result["data"]
    assert len(corpus._json(data).encode()) <= 2048
    assert data["query"] == query[:len(data["query"])] and "copper" not in data["query"]
    assert data["query_echo_omitted_characters"] == len(query) - len(data["query"]) > 0
    assert any("echo shortened" in warning for warning in data["query_warnings"])
    # The only matching token was removed from the echo, but remains in the
    # original query used by SQL ranking.
    assert data["total_matching"] == 1
    assert data["omitted_hits"] == 1 - len(data["hits"])
    assert data["query_terms_selected"] == len(set(corpus._tokens(query)))


def test_minimum_context_empty_term_query_still_has_bounded_metadata(area):
    _, store = area
    result = search(store, "。" * 4000, context_bytes=2048)
    assert result["ok"]
    data = result["data"]
    assert not data["hits"] and data["query_terms_selected"] == 0
    assert data["query_echo_omitted_characters"] > 0
    assert len(corpus._json(data).encode()) <= 2048


@pytest.mark.parametrize("filtered", [False, True])
def test_lightweight_search_scope_preserves_legacy_ranking_and_currentness(area, filtered):
    source, store = area
    identities = []
    for index in range(7):
        source.write_bytes(project(parameter=f"{index + 1}.5mm"))
        admitted = corpus.execute(request(
            store, "ingest", source_path=str(source), source_key=f"family/named_reference_{index}.aedt",
            expected_generation=index, request_id=f"rank-{index}",
        ))
        assert admitted["ok"]
        identities.append(admitted["data"]["source"]["source_id"])
    with closing(sqlite3.connect(store)) as db, db:
        db.execute("UPDATE sources SET status='failed' WHERE source_id=?", (identities[5],))
        db.execute("UPDATE sources SET scanner_revision='old-scanner' WHERE source_id=?", (identities[6],))
        # A separately labeled exact duplicate must still be removed only
        # after the unchanged bounded ranked pool is selected.
        db.execute("UPDATE cards SET card_json=(SELECT card_json FROM cards WHERE source_id=?) WHERE source_id=?",
                   (identities[0], identities[4]))
    query = "named_reference_2 copper Ceramic feed_pos"
    fields = {"source_ids": identities[1:]} if filtered else {}
    with corpus._database(str(store)) as db:
        before = corpus._identity(db)
        actual = corpus._search(db, {"query": query, "limit": 8, "context_bytes": 65536, **fields})
        terms = list(dict.fromkeys(corpus._tokens(query)))[:128]
        scope = "s.status='current' AND s.scanner_revision=?"
        scope_values = [corpus.SCANNER_REVISION]
        if filtered:
            scope += " AND s.source_id IN (" + ",".join("?" for _ in fields["source_ids"]) + ")"
            scope_values.extend(fields["source_ids"])
        base = (" FROM terms t JOIN cards c ON c.design_id=t.design_id JOIN sources s ON s.source_id=c.source_id"
                " WHERE t.term IN (" + ",".join("?" for _ in terms) + ") AND " + scope)
        values = [*terms, *scope_values]
        matching = db.execute("SELECT count(DISTINCT c.design_id)" + base, values).fetchone()[0]
        total, average = db.execute(
            "SELECT count(*),coalesce(avg(c.index_weight),1) FROM cards c JOIN sources s ON s.source_id=c.source_id WHERE " + scope,
            scope_values,
        ).fetchone()
        frequency = dict(db.execute("SELECT t.term,count(*)" + base + " GROUP BY t.term", values))

        def legacy_relevance(term, weight, length):
            inverse = math.log1p((total - frequency[term] + 0.5) / (frequency[term] + 0.5))
            return inverse * weight * 2.2 / (weight + 1.2 * (0.25 + 0.75 * length / average))

        db.create_function("legacy_relevance", 3, legacy_relevance, deterministic=True)
        legacy = db.execute(
            "SELECT c.*,s.source_key,s.revision,sum(legacy_relevance(t.term,t.weight,c.index_weight)) AS score,"
            "corpus_named(s.source_key,c.design_name) AS named,group_concat(t.term,' ') AS matched"
            + base + " GROUP BY c.design_id ORDER BY named DESC,score DESC,s.source_key COLLATE BINARY,c.design_name COLLATE BINARY LIMIT ?",
            [*values, 64],
        ).fetchall()
        unique, seen = [], set()
        for row in legacy:
            if row["card_json"] not in seen:
                unique.append(row)
                seen.add(row["card_json"])
        assert actual["total_matching"] == matching
        assert [hit["design_id"] for hit in actual["hits"]] == [row["design_id"] for row in unique]
        assert actual["hits"][0]["source_id"] == identities[2]
        for hit, row in zip(actual["hits"], unique):
            assert hit["score"] == pytest.approx(row["score"], abs=1e-12)
            assert hit["source_key"] == row["source_key"] and hit["source_revision"] == row["revision"]
        assert corpus._identity(db) == before


def test_search_loads_full_cards_only_for_the_bounded_ranked_pool(area):
    source, store = area
    first = ingest(source, store)
    assert first["ok"]
    with corpus._database(str(store)) as db:
        original = db.execute("SELECT * FROM cards").fetchone()
        terms = db.execute("SELECT term,weight FROM terms WHERE design_id=?", (original["design_id"],)).fetchall()
        for index in range(70):
            identity = f"design-extra-{index:03d}"
            db.execute("INSERT INTO cards VALUES(?,?,?,?,?)", (
                identity, original["source_id"], f"design-{index:03d}", original["card_json"], original["index_weight"],
            ))
            db.executemany("INSERT INTO terms VALUES(?,?,?)", [(term, identity, weight) for term, weight in terms])
        traced = []
        db.set_trace_callback(traced.append)
        result = corpus._search(db, {"query": "copper Ceramic", "limit": 8, "context_bytes": 65536})
        db.set_trace_callback(None)
        hydrated = [statement for statement in traced if statement.startswith("SELECT card_json FROM cards WHERE design_id=")]
        assert result["total_matching"] == 71 and len(result["hits"]) == 1
        assert len(hydrated) == 64
        ranked, = [statement for statement in traced if " AS score," in statement]
        assert "MATERIALIZED" in ranked and "card_json" not in ranked and "payload" not in ranked


def test_capacity_bound_explicit_refresh_invalidates(area, monkeypatch):
    source, store = area
    first = ingest(source, store)
    source.write_bytes(project(parameter="12.5mm"))
    monkeypatch.setattr(corpus, "MAX_STORED_SOURCE_BYTES", 1)
    result = ingest(source, store, 1, source_id=first["data"]["source"]["source_id"])
    assert not result["ok"] and result["generation"] == 2
    assert search(store, "Ceramic")["data"]["hits"] == []


def test_source_capacity_exact_boundary_retains_read_and_removal(area, monkeypatch):
    source, store = area
    assert corpus.MAX_STORED_SOURCE_BYTES == 2 * 1024**3
    monkeypatch.setattr(corpus, "MAX_STORED_SOURCE_BYTES", len(source.read_bytes()))
    first = ingest(source, store)
    assert first["ok"] and first["generation"] == 1
    refused = corpus.execute(request(
        store, "ingest", source_path=str(source), source_key="second.aedt",
        expected_generation=1, request_id="source-capacity-refusal",
    ))
    assert not refused["ok"] and refused["error"]["code"] == "CORPUS_CAPACITY"
    assert refused["generation"] == 1
    assert corpus.execute(request(store, "list"))["data"]["total"] == 1
    assert search(store, "Ceramic")["data"]["hits"]
    status = corpus.execute(request(store, "request_status", lookup_request_id="source-capacity-refusal"))
    assert status["data"]["result"] == refused
    removed = corpus.execute(request(
        store, "remove", source_id=first["data"]["source"]["source_id"],
        expected_generation=1, request_id="remove-after-source-capacity",
    ))
    assert removed["ok"] and removed["generation"] == 2
    assert corpus.execute(request(store, "list"))["data"]["total"] == 0


@pytest.mark.parametrize("page_size", [4096, 8192])
def test_database_capacity_uses_existing_page_size(area, page_size):
    _, store = area
    assert corpus.MAX_DATABASE_BYTES == 3 * 1024**3
    with closing(sqlite3.connect(store)) as db:
        db.execute(f"PRAGMA page_size={page_size}")
        db.execute("VACUUM")
    with corpus._database(str(store)) as db:
        actual_size = db.execute("PRAGMA page_size").fetchone()[0]
        maximum = db.execute("PRAGMA max_page_count").fetchone()[0]
        assert actual_size == page_size
        assert maximum * actual_size == corpus.MAX_DATABASE_BYTES


def test_database_capacity_rolls_back_growth_and_preserves_read_remove(area, monkeypatch):
    source, store = area
    first = ingest(source, store)
    with closing(sqlite3.connect(store)) as db:
        size = db.execute("PRAGMA page_size").fetchone()[0]
        pages = db.execute("PRAGMA page_count").fetchone()[0]
    monkeypatch.setattr(corpus, "MAX_DATABASE_BYTES", size * pages)
    source.write_bytes(project() + b"opaque-attachment" * 20000)
    refused = corpus.execute(request(
        store, "ingest", source_path=str(source), source_key="large.aedt",
        expected_generation=1, request_id="database-capacity-growth",
    ))
    assert not refused["ok"] and refused["error"]["code"] == "STORE_UNAVAILABLE"
    assert refused["corpus_id"] is None and refused["generation"] is None
    status = corpus.execute(request(store, "request_status", lookup_request_id="database-capacity-growth"))
    assert status["data"]["status"] == "not_committed"
    assert corpus.execute(request(store, "list"))["data"]["total"] == 1
    assert search(store, "Ceramic")["data"]["hits"]
    removed = corpus.execute(request(
        store, "remove", source_id=first["data"]["source"]["source_id"],
        expected_generation=1, request_id="remove-after-database-capacity",
    ))
    assert removed["ok"] and removed["generation"] == 2


def test_symlink_source_or_store_sidecar_refused(area):
    source, store = area
    link = source.parent / "linked.aedt"
    try:
        link.symlink_to(source)
    except OSError:
        pytest.skip("Symlinks unavailable on this host")
    failed = ingest(link, store)
    assert not failed["ok"] and failed["error"]["code"] == "UNSAFE_PATH"
    other_store = source.parent / "other.sqlite3"
    Path(str(other_store) + "-journal").symlink_to(source)
    refused = corpus.execute(request(other_store, "list"))
    assert not refused["ok"] and refused["error"]["code"] == "UNSAFE_PATH"
    assert source.read_bytes() == project()


def test_hardlink_source_refused(area):
    source, store = area
    link = source.parent / "hardlink.aedt"
    try:
        os.link(source, link)
    except OSError:
        pytest.skip("Hardlinks unavailable on this host")
    result = ingest(link, store)
    assert not result["ok"] and result["error"]["code"] == "UNSAFE_PATH"


def test_hardlinked_journal_is_refused_without_touching_target(area):
    source, store = area
    try:
        os.link(source, str(store) + "-journal")
    except OSError:
        pytest.skip("Hardlinks unavailable on this host")
    result = corpus.execute(request(store, "list"))
    assert result["error"]["code"] == "UNSAFE_PATH"
    assert source.read_bytes() == project()


def test_windows_reparse_ancestor_is_refused(area, monkeypatch):
    source, store = area
    original = Path.lstat
    def lstat(path):
        observed = original(path)
        if path == source.parent:
            return SimpleNamespace(st_mode=observed.st_mode, st_file_attributes=0x400)
        return observed
    monkeypatch.setattr(Path, "lstat", lstat)
    result = corpus.execute(request(store, "list"))
    assert result["error"]["code"] == "UNSAFE_PATH"


def test_concurrent_initial_mutations_serialize_generation(area):
    source, store = area
    corpus.execute(request(store, "list"))
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: ingest(source, store), range(2)))
    assert sum(result["ok"] for result in results) == 1
    assert {r["error"]["code"] for r in results if not r["ok"]} == {"STALE_CORPUS_GENERATION"}
    assert corpus.execute(request(store, "list"))["generation"] == 1


def test_unrecognized_database_is_not_modified(area):
    _, store = area
    with closing(sqlite3.connect(store)) as db, db:
        db.execute("CREATE TABLE important(x)")
        db.execute("INSERT INTO important VALUES('keep')")
    result = corpus.execute(request(store, "list"))
    assert result["error"]["code"] == "STORE_UNRECOGNIZED"
    with closing(sqlite3.connect(store)) as db, db:
        assert db.execute("SELECT x FROM important").fetchone()[0] == "keep"


def test_cli_output_collision_prevents_mutation_and_replay_recovers(area):
    source, store = area
    req = source.parent / "request.json"
    output = source.parent / "result.json"
    req.write_text(json.dumps(request(store, "ingest", source_path=str(source), source_key="patch.aedt",
                                      expected_generation=0, request_id="cli-once")), encoding="utf-8")
    output.write_text("occupied", encoding="utf-8")
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[2])}
    args = [sys.executable, "-m", "hfss_designer.corpus", "--request", str(req), "--output", str(output)]
    blocked = subprocess.run(args, capture_output=True, env=env, timeout=15)
    assert blocked.returncode != 0 and not store.exists()
    output.unlink()
    succeeded = subprocess.run(args, capture_output=True, env=env, timeout=15)
    assert succeeded.returncode == 0, succeeded.stderr
    assert json.loads(output.read_text())["generation"] == 1
    output.unlink()
    replay = subprocess.run(args, capture_output=True, env=env, timeout=15)
    assert replay.returncode == 0
    assert json.loads(output.read_text())["replayed"] is True


def test_extractor_import_does_not_import_or_launch_native_solver():
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[2])}
    completed = subprocess.run(
        [sys.executable, "-B", "-c",
         "import sys; from hfss_designer.corpus_extract import extract_cards; "
         "extract_cards(sys.stdin.buffer.read()); "
         "assert not any(x.startswith(('ansys','pyaedt')) for x in sys.modules)"],
        input=project(), capture_output=True, env=env, timeout=15,
    )
    assert completed.returncode == 0, completed.stderr
