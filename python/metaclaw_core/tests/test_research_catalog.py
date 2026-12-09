"""Bibliography merge identity, preservation, reversibility and input parity."""

from copy import deepcopy
import json
from pathlib import Path

import pytest

from metaclaw_core.research_catalog import (
    CatalogError, FLAG_FIELDS, apply_plan, check_input_statistics,
    hierarchy_counts, hierarchy_nodes, main, normalize_arxiv, normalize_doi,
    normalize_title, plan_import, read_csv_records, read_data, validate_records,
    write_data,
)


ROOT = Path(__file__).resolve().parents[3]
INPUT = ROOT / "research/papers/metahz-research-200"
STAMP = "2026-09-17T04:00:00.000+00:00"


def paper(identifier="one", title="Metasurface design", **fields):
    return {"id": identifier, "title": title, "schema_version": "3.0",
            "year": 2025, "authors": ["Ada Example"], "authors_display": "Ada Example",
            "authors_complete": True, "status": "Published", "doi": None,
            "arxiv_id": None, "url": "https://example.org/paper", "url_type": "paper",
            "taxonomy": ["Design"], "hierarchy_paths": ["Design > Methods > Inverse"],
            "methods": ["Inverse"], "tags": [], "agentic": None, **fields}


NAV = {"top_level": ["Design", "Hardware"], "hierarchy": {
    "Design": {"Methods": ["Inverse", {"Deep": ["Inverse"]}]}, "Hardware": ["Inverse"],
}}


def plan(old, incoming, navigation=NAV):
    return plan_import({"schema_version": 1, "taxonomy": [], "papers": old}, incoming,
                       navigation, batch_id="test", source_file="papers.json", timestamp=STAMP)


@pytest.fixture(scope="module")
def package():
    return {
        "papers": read_data(INPUT / "metahz_research_200.json"),
        "navigation": read_data(INPUT / "metahz_research_200_taxonomy.json"),
        "stats": read_data(INPUT / "metahz_research_200_stats.json"),
        "legacy": read_data(INPUT / "legacy-research-titles-67.json"),
    }


@pytest.fixture(scope="module")
def merged(package):
    return plan_import(package["legacy"], package["papers"], package["navigation"],
                       batch_id="metahz-research-200", source_file="metahz_research_200.json",
                       expected_stats=package["stats"], timestamp=STAMP)


def test_supplied_csv_json_statistics_and_nullable_flags_agree(package):
    incoming = package["papers"]
    assert len(incoming) == 200
    assert read_csv_records(INPUT / "metahz_research_200.csv") == incoming
    assert check_input_statistics(incoming, package["stats"])["discrepancies"] == []
    assert sum(p["year"] < 2020 for p in incoming) == 120
    assert any(p["authors_complete"] is False for p in incoming)
    assert any(p["agentic"] is None for p in incoming)
    assert all(p.get(flag) is None or type(p[flag]) is bool for p in incoming for flag in FLAG_FIELDS)


def test_clean_import_is_200_distinct_records_with_every_original_field(package):
    result = plan([], package["papers"], package["navigation"])
    assert result["report"]["inserted"] == 200
    assert result["report"]["final_count"] == 200
    for original, imported in zip(package["papers"], result["catalog_after"]["papers"]):
        assert {key: imported[key] for key in original} == original
        assert "category" not in imported and "summary" not in imported and "conf" not in imported


def test_real_merge_accounts_for_200_preserves_67_and_keeps_linked_versions(package, merged):
    report = merged["report"]
    assert (report["inserted"], report["matched"], report["unchanged"], report["review"]) == (174, 25, 0, 1)
    assert (report["existing_count"], report["new_records"], report["final_count"]) == (67, 175, 242)
    assert report["preserved_old_only_count"] == 42
    assert report["input_statistics"]["discrepancies"] == []
    assert report["unknown_paths"] == []
    after = {p["id"]: p for p in merged["catalog_after"]["papers"]}
    for original in package["legacy"]["papers"]:
        current = after[original["id"]]
        for key, value in original.items():
            if key == "aliases":
                assert all(alias in current[key] for alias in value)
            else:
                assert current[key] == value, (original["id"], key)
    for row, original in zip(report["rows"], package["papers"]):
        snapshots = after[row["catalog_id"]]["source_records"]
        assert any(snapshot["row_number"] == row["row_number"] and snapshot["record"] == original for snapshot in snapshots)
    review = next(row for row in report["rows"] if row["disposition"] == "review")
    assert review["match_basis"] == "preprint_and_published_versions"
    preprint, published = after[review["catalog_id"]], after[review["related_ids"][0]]
    assert preprint["status"] == "Preprint"
    assert published["publication_status"] == "published"
    assert preprint["related_records"][0]["id"] == published["id"]
    assert published["related_records"][0]["id"] == preprint["id"]


def test_repeat_import_is_exactly_idempotent_including_metadata_and_provenance(package, merged):
    again = plan_import(merged["catalog_after"], package["papers"], package["navigation"],
                        batch_id="metahz-research-200", source_file="metahz_research_200.json",
                        expected_stats=package["stats"], timestamp="2026-09-18T00:00:00.000+00:00")
    assert again["catalog_after"] == merged["catalog_after"]
    assert (again["report"]["inserted"], again["report"]["matched"], again["report"]["unchanged"], again["report"]["review"]) == (0, 0, 200, 0)
    assert again["report"]["final_count"] == 242


def test_full_hierarchy_has_unique_complete_paths_and_distinct_parent_counts(package, merged):
    nodes = hierarchy_nodes(package["navigation"])
    assert len(nodes) == len(set(nodes)) == 92
    assert merged["report"]["hierarchy_leaf_count"] == 85
    assert merged["report"]["parent_counts"] == package["stats"]["multi_label_category_counts"]
    sample = [paper(taxonomy=["Design", "Hardware"], hierarchy_paths=[
        "Design", "Design > Methods > Inverse", "Design > Methods > Deep > Inverse", "Hardware > Inverse",
    ]), paper("root-only", "Root-only member", taxonomy=["Design"], hierarchy_paths=[])]
    counts = hierarchy_counts(sample, NAV)
    assert counts["Design"] == 2
    assert counts["Design > Methods"] == counts["Design > Methods > Deep > Inverse"] == 1
    assert counts["Hardware > Inverse"] == 1
    assert len(hierarchy_nodes(NAV)) == 7


def test_normalization_retains_meaningful_symbols_and_arxiv_versions():
    assert normalize_doi(" DOI: 10.1234/Ab C ") == "10.1234/abc"
    assert normalize_doi("https://DX.DOI.ORG/10.1234/ABC") == "10.1234/abc"
    assert normalize_arxiv("https://arxiv.org/pdf/2604.01480v3.pdf") == "2604.01480"
    assert normalize_arxiv("arXiv:physics/0601001v2") == "physics/0601001"
    assert normalize_title("  Space–time:  ‘EM’  ") == normalize_title("space-time:'EM'")
    assert normalize_title("EM + 2") != normalize_title("EM - 2")
    assert normalize_title("2D design") != normalize_title("3D design")


def test_same_doi_retains_id_url_slug_notes_and_richer_authors():
    old = paper("old", "Original title", doi="10.1234/ABC", url="https://doi.org/10.1234/ABC",
                slug="saved-slug", notes="User annotation", authors=["Ada Example", "Bob Person"],
                authors_display="Ada Example; Bob Person", agentic=False, taxonomy=["Hardware"])
    incoming = paper("new", "Alternative title", doi="doi: 10.1234/abc", url="https://example.org/program",
                     url_type="source_listing", slug="new-slug", authors=["Ada Example"],
                     authors_complete=False, agentic=True)
    result = plan([old], [incoming])["catalog_after"]["papers"][0]
    for key in ("id", "url", "slug", "notes", "authors", "authors_display", "authors_complete"):
        assert result[key] == old[key]
    assert result["url_type"] == old["url_type"]
    assert result["id_aliases"] == ["new"]
    assert result["taxonomy"] == ["Hardware", "Design"]
    assert result["agentic"] is True
    assert result["source_records"][0]["record"] == incoming


@pytest.mark.parametrize("old,new,basis", [
    (paper(doi="10.1234/old"), paper("new", doi="10.1234/new"), "doi_conflict"),
    (paper(arxiv_id="2501.00001"), paper("new", arxiv_id="2501.00002"), "arxiv_id_conflict"),
    (paper(), paper("new", authors=["Distinct Researcher"]), "author_conflict"),
    (paper(), paper("new", year=2024), "publication_year_conflict"),
    (paper(status="Published", doi="10.1234/old"), paper("new", status="Preprint", arxiv_id="2501.00001"), "preprint_and_published_versions"),
])
def test_ambiguous_identity_keeps_both_records_for_review(old, new, basis):
    result = plan([old], [new])
    assert result["report"]["review"] == 1
    assert result["report"]["rows"][0]["match_basis"] == basis
    assert result["report"]["final_count"] == 2


def test_arxiv_versions_merge_and_missing_title_corroboration_does_not():
    result = plan([paper(arxiv_id="2501.00001v1")], [paper("new", arxiv_id="2501.00001v2")])
    assert result["report"]["matched"] == 1
    assert result["catalog_after"]["papers"][0]["arxiv_id"] == "2501.00001v1"
    uncertain = plan([paper(authors=[], year=None)], [paper("new", authors=[], year=None)])
    assert uncertain["report"]["review"] == 1


def test_same_internal_id_with_distinct_identity_is_retained_with_reversible_alias():
    result = plan([paper()], [paper(title="Completely distinct research", doi="10.1234/new")])
    records = result["catalog_after"]["papers"]
    assert len({p["id"] for p in records}) == 2
    assert records[1]["id_aliases"] == ["one"]
    assert records[1]["source_records"][0]["record"]["id"] == "one"
    assert result["report"]["review"] == 1


def test_unknown_paths_are_preserved_and_reported_without_classification():
    incoming = paper(hierarchy_paths=["Design > Unmapped"], agentic=None)
    result = plan([paper("old-only", "Existing unclassified paper", taxonomy=[], hierarchy_paths=[])], [incoming])
    imported = result["catalog_after"]["papers"][1]
    assert imported["hierarchy_paths"] == ["Design > Unmapped"]
    assert imported["agentic"] is None
    assert result["report"]["unknown_paths"] == [{"id": "one", "path": "Design > Unmapped"}]


def test_csv_false_is_false_blank_is_null_and_invalid_boolean_rejected(tmp_path):
    path = tmp_path / "flags.csv"
    path.write_text("id,title,authors,agentic,usesLLM,year\none,Design,Ada Example,false,,2025\n", encoding="utf-8")
    row = read_csv_records(path)[0]
    assert row["agentic"] is False and row["usesLLM"] is None
    assert row["authors"] == ["Ada Example"]
    path.write_text("id,agentic\none,False-ish\n", encoding="utf-8")
    with pytest.raises(CatalogError, match="true, false, or blank"):
        read_csv_records(path)


def test_dry_run_is_nonmutating_apply_backs_up_and_rejects_stale_or_existing_backup(tmp_path):
    old = {"schema_version": 1, "taxonomy": [], "papers": [paper("old", "Old paper")]}
    original = deepcopy(old)
    result = plan_import(old, [paper("new", "New paper")], NAV, batch_id="test", source_file="input.json", timestamp=STAMP)
    assert old == original
    catalog_path, backup = tmp_path / "catalog.yaml", tmp_path / "backup.yaml"
    write_data(catalog_path, old)
    original_bytes = catalog_path.read_bytes()
    write_data(backup, {"existing": "must survive"})
    with pytest.raises(FileExistsError):
        apply_plan(result, catalog_path, backup)
    assert catalog_path.read_bytes() == original_bytes
    backup.unlink()
    receipt = apply_plan(result, catalog_path, backup)
    assert receipt["applied"] is True
    assert backup.read_bytes() == original_bytes
    assert read_data(catalog_path) == result["catalog_after"]
    with pytest.raises(CatalogError, match="changed after the dry run"):
        apply_plan(result, catalog_path, tmp_path / "second-backup.yaml")


@pytest.mark.parametrize("value", ["false", 0, 1, [], {}])
def test_json_non_boolean_flags_are_rejected(value):
    with pytest.raises(CatalogError, match="Boolean or null"):
        validate_records([paper(agentic=value)])


def test_json_duplicate_keys_and_nonfinite_numbers_fail_closed(tmp_path):
    path = tmp_path / "invalid.json"
    path.write_text('{"id": "a", "id": "b"}', encoding="utf-8")
    with pytest.raises(CatalogError, match="Duplicate mapping key"):
        read_data(path)
    path.write_text('{"value": NaN}', encoding="utf-8")
    with pytest.raises(CatalogError, match="Nonfinite"):
        read_data(path)


@pytest.mark.parametrize("collision", ["catalog", "papers", "taxonomy", "stats", "csv"])
def test_cli_plan_rejects_output_aliasing_any_input_before_mutation(tmp_path, collision):
    paths = {key: tmp_path / (key + ".yaml") for key in ("catalog", "papers", "taxonomy", "stats", "csv")}
    for key, path in paths.items():
        path.write_text(key, encoding="utf-8")
    before = {key: path.read_bytes() for key, path in paths.items()}
    args = ["plan", "--batch-id", "test", "--output", str(paths[collision].parent / "." / paths[collision].name)]
    for key, path in paths.items():
        args.extend(["--" + key, str(path)])
    with pytest.raises(SystemExit) as error:
        main(args)
    assert error.value.code == 2
    assert {key: path.read_bytes() for key, path in paths.items()} == before


@pytest.mark.parametrize("collision", ["plan", "catalog", "backup"])
def test_cli_apply_rejects_report_aliasing_plan_catalog_or_backup(tmp_path, collision):
    paths = {key: tmp_path / (key + ".yaml") for key in ("plan", "catalog", "backup")}
    for key, path in paths.items():
        path.write_text(key, encoding="utf-8")
    before = {key: path.read_bytes() for key, path in paths.items()}
    args = ["apply", "--report", str(paths[collision])]
    for key, path in paths.items():
        args.extend(["--" + key, str(path)])
    with pytest.raises(SystemExit) as error:
        main(args)
    assert error.value.code == 2
    assert {key: path.read_bytes() for key, path in paths.items()} == before


def test_edited_plan_cannot_remove_existing_papers(tmp_path):
    result = plan([paper("old", "Old paper")], [paper("new", "New paper")])
    result["catalog_after"]["papers"] = result["catalog_after"]["papers"][1:]
    path = tmp_path / "catalog.yaml"
    write_data(path, result["catalog_before"])
    with pytest.raises(CatalogError, match="remove existing paper IDs"):
        apply_plan(result, path, tmp_path / "backup.yaml")
    assert read_data(path) == result["catalog_before"]
    assert not (tmp_path / "backup.yaml").exists()


@pytest.mark.parametrize("field,value", [("doi", "N/A"), ("doi", "not-a-doi"),
                                          ("arxiv_id", "unknown"), ("arxiv_id", "2519.00001")])
def test_malformed_identifier_never_matches_distinct_work_and_remains_reported(field, value):
    old = paper("old", "Completely different work", year=1999, authors=["Other Person"], **{field: value})
    incoming = paper("new", "A modern metasurface", **{field: value})
    result = plan([old], [incoming])
    assert result["report"]["matched"] == 0
    assert result["report"]["final_count"] == 2
    assert len(result["report"]["invalid_identifiers"]) == 2
    assert result["catalog_after"]["papers"][1][field] == value


def test_invalid_identifier_falls_back_to_corroborated_title():
    result = plan([paper("old", doi="N/A")], [paper("new", doi="N/A")])
    assert result["report"]["matched"] == 1
    assert result["report"]["rows"][0]["match_basis"].startswith("title_")
    assert result["report"]["invalid_identifiers"] == [{"id": "old", "field": "doi", "value": "N/A"}]
