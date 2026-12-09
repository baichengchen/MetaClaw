"""Offline regression coverage for the public paper bibliography and CSV import."""

from datetime import date, datetime
from metaclaw_core.yaml_io import loads
from pathlib import Path
import re
import unicodedata
from urllib.parse import unquote, urlsplit

import pytest


CATALOG = loads(
    (Path(__file__).parent / "static" / "research-titles.yaml").read_text(encoding="utf-8")
)
PAPERS = CATALOG["papers"]
LEGACY_PAPERS = [paper for paper in PAPERS if "category" in paper]


def normalized_title(title):
    return "".join(
        char for char in unicodedata.normalize("NFKC", title).casefold()
        if char.isalnum()
    )


def assert_https_citation(url):
    assert isinstance(url, str) and url == url.strip(), repr(url)
    parsed = urlsplit(url)
    assert parsed.scheme == "https" and parsed.hostname, url
    assert not parsed.username and not parsed.password, url
    assert parsed.hostname not in {"localhost", "127.0.0.1", "example.com"}, url
    assert not re.search(r"\s|[<>]", url), url
    assert parsed.path and parsed.path != "/search", url


def test_reviewed_catalog_is_complete_and_uses_named_subject_categories():
    assert CATALOG["schema_version"] == 1
    assert CATALOG["scope"].strip() and CATALOG["classification_basis"].strip()
    assert len(PAPERS) >= 32, "Do not silently drop reviewed publications."
    assert sum(paper["year"] in {2025, 2026} for paper in PAPERS) >= 14
    topics = CATALOG["taxonomy"]
    topic_ids = [topic["id"] for topic in topics]
    assert len(topic_ids) == len(set(topic_ids))
    for topic in topics:
        assert all(topic[field].strip() for field in ("id", "label", "description"))
    assert len(LEGACY_PAPERS) >= 67, "Do not drop prior records or their legacy metadata."
    for paper in LEGACY_PAPERS:
        assert paper["category"] in topic_ids, paper["id"]
        for field in ("id", "title", "conf", "venue_full", "subtopic", "summary"):
            value = paper.get(field)
            assert isinstance(value, str) and value.strip(), (paper["id"], field)
            assert value.strip().casefold() not in {"unknown", "n/a", "tbd", "-"}
        assert paper["publication_type"] in {"conference_paper", "journal_article"}
        assert paper["publication_status"] in {"published", "accepted"}, paper["id"]
        assert not ({"relevance", "relevance_score", "relevance_pct"} & paper.keys())


def test_publication_identity_is_unique_even_across_alias_profiles():
    for values in (
        [paper["id"] for paper in PAPERS],
        [paper["doi"].casefold() for paper in PAPERS if paper.get("doi")],
    ):
        assert len(values) == len(set(values)), "Duplicate bibliographic identity."
    by_title = {}
    for paper in PAPERS:
        by_title.setdefault(normalized_title(paper["title"]), []).append(paper)
    for versions in by_title.values():
        if len(versions) > 1:
            for version in versions:
                related_ids = {item["id"] for item in version.get("related_records", [])}
                assert {other["id"] for other in versions if other is not version} <= related_ids
    # Conference programs can cite multiple distinct papers on the same page.
    # The DOI and normalized title, rather than a shared URL, identify a paper.
    assert sum(paper["title"].startswith("AutoMS:") for paper in PAPERS) == 1
    assert sum(paper["title"].startswith("RFlens:") for paper in PAPERS) == 1


def test_review_timestamp_and_publication_dates_preserve_supported_precision():
    stamp = CATALOG["updated_at"]
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}(?:Z|[+-]\d{2}:\d{2})", stamp)
    reviewed = datetime.fromisoformat(stamp.replace("Z", "+00:00"))
    assert reviewed.utcoffset() is not None
    for paper in PAPERS:
        assert type(paper["year"]) is int
        assert 1900 <= paper["year"] <= reviewed.year, paper["id"]
        published = paper.get("published")
        if published is not None:
            assert re.fullmatch(r"\d{4}(?:-\d{2}){0,2}", published), paper["id"]
            parts = [int(part) for part in published.split("-")]
            assert parts[0] == paper["year"], paper["id"]
            parsed = date(*(parts + [1] * (3 - len(parts))))
            assert parsed <= reviewed.date(), paper["id"]
        if paper.get("added_in_review"):
            assert date.fromisoformat(paper["added_in_review"]) <= reviewed.date()
        if paper.get("added_in_import"):
            assert date.fromisoformat(paper["added_in_import"]) <= reviewed.date()


def test_each_paper_has_https_evidence_and_consistent_doi_links():
    for paper in PAPERS:
        sources = paper.get("sources") or [paper.get("source_url")]
        assert isinstance(sources, list) and all(sources), paper["id"]
        for url in [paper["url"], *sources]:
            assert_https_citation(url)
        doi = paper.get("doi")
        if doi is not None:
            assert re.fullmatch(r"10\.\d{4,9}/\S+", doi), paper["id"]
        primary = urlsplit(paper["url"])
        if primary.hostname == "doi.org":
            assert doi and unquote(primary.path.lstrip("/")).casefold() == doi.casefold()


@pytest.mark.parametrize("identifier,title,conf,year,category,doi", [
    ("cgmm-2025", "CGMM: Non-Invasive Continuous Glucose Monitoring in Wearables Using Metasurfaces", "MobiCom", 2025, "biomedical_sensing", "10.1145/3680207.3723474"),
    ("gpms-2024", "GPMS: Enabling Indoor GNSS Positioning using Passive Metasurfaces", "MobiCom", 2024, "rf_sensing", "10.1145/3636534.3690702"),
    ("rfocus-2020", "RFocus: Beamforming Using Thousands of Passive Antennas", "NSDI", 2020, "wavefront_coverage", None),
    ("metagen-2025", "MetaGen: LLM-Driven Generative Framework for Intelligent Metasurface Element", "MobiSys", 2025, "inverse_design", "10.1145/3711875.3729129"),
    ("automs-2024", "AutoMS: Automated Service for mmWave Coverage Optimization using Low-cost Metasurfaces", "MobiCom", 2024, "wavefront_coverage", "10.1145/3636534.3649347"),
    ("rflens-2021", "RFlens: Metasurface-Enabled Beamforming for IoT Communication and Sensing", "MobiCom", 2021, "isac", "10.1145/3447993.3483238"),
])
def test_corrected_publication_metadata_cannot_regress(identifier, title, conf, year, category, doi):
    paper = next(row for row in PAPERS if row["id"] == identifier)
    assert (paper["title"], paper["conf"], paper["year"], paper["category"], paper.get("doi")) == (
        title, conf, year, category, doi,
    )
    if identifier == "rfocus-2020":
        assert paper["url"] == "https://www.usenix.org/conference/nsdi20/presentation/arun"


def test_internal_project_handoffs_are_excluded_from_publications():
    project_names = {
        normalized_title(name) for name in (
            "Capacitive Touch Sensor", "capacitive_touch_sensor",
            "Polar-SRR FlowForm 60 GHz handoff", "polar_srr_flowform",
            "RoS Circular RF Latching Button", "rf_latching_retroreflector_button",
        )
    }
    for paper in PAPERS:
        assert normalized_title(paper["id"]) not in project_names
        assert normalized_title(paper["title"]) not in project_names


def test_csv_import_preserves_every_source_row_and_original_column():
    filename = "metahz_rf_em_research_addon.csv"
    receipt = next(record for record in CATALOG["imports"] if record["source_file"] == filename)
    imported = [paper for paper in PAPERS if paper.get("import_provenance", {}).get("source_file") == filename]
    assert receipt["row_count"] == 47
    assert len(imported) == receipt["row_count"]
    assert {paper["import_provenance"]["row_number"] for paper in imported} == set(range(2, 49))
    assert sum(paper["import_provenance"]["action"] == "added" for paper in imported) == receipt["added_count"] == 35
    assert sum(paper["import_provenance"]["action"] == "merged" for paper in imported) == receipt["merged_count"] == 12
    assert receipt["excluded_count"] == 0
    columns = {
        "title", "authors", "year", "venue", "category", "domain", "design_paradigm",
        "agentic", "llm", "prototype", "status", "doi", "url", "priority", "notes",
    }
    for paper in imported:
        raw = paper["imported_metadata"]
        assert set(raw) == columns, paper["id"]
        assert all(isinstance(value, str) for value in raw.values()), paper["id"]
        assert normalized_title(raw["title"]) == normalized_title(paper["title"])
        assert int(raw["year"]) == paper["year"]
        if raw["doi"]:
            assert raw["doi"].casefold() == paper["doi"].casefold()
        assert raw["url"] in paper["sources"]


def test_imported_claims_and_accepted_papers_keep_their_evidence_status():
    for paper in LEGACY_PAPERS:
        assert paper["metadata_status"] in {"primary_source_reviewed", "user_supplied"}
        provenance = paper.get("import_provenance")
        if not provenance:
            continue
        raw = paper["imported_metadata"]
        if provenance["action"] == "added":
            assert paper["metadata_status"] == "user_supplied"
            assert "added_in_review" not in paper
            assert paper["summary"] != raw["notes"]
            assert len(paper["authors"]) == len(set(paper["authors"]))
        else:
            assert paper["metadata_status"] == "primary_source_reviewed"
        if raw["status"] == "Accepted / forthcoming":
            assert paper["publication_status"] == "accepted"
            assert "published" not in paper
    accepted = {paper["id"] for paper in PAPERS if paper.get("publication_status") == "accepted"}
    assert accepted == {"metavenom-2026", "metascatter-2026", "metasurface-mmwave-imaging-attack-2026", "metavision-2026"}


def test_merge_retains_complete_reviewed_authors_and_distinct_shared_program_papers():
    paper = next(paper for paper in PAPERS if paper["id"] == "metacircuit-embedded-inverse-design-2026")
    assert paper["authors"][:2] == ["Ming Xu", "Song Zha"]
    assert "et al." in paper["imported_metadata"]["authors"]
    program_url = "https://www.sigmobile.org/mobicom/2026/accepted.html"
    shared = {paper["id"] for paper in PAPERS if paper["url"] == program_url}
    assert shared == {"metavenom-2026", "metascatter-2026"}
    assert next(paper for paper in PAPERS if paper["id"] == "metascatter-2026")["category"] == "acoustic_metasurfaces"
    assert next(paper for paper in PAPERS if paper["id"] == "self-evolving-agentic-metasurface-inverse-design-2026")["category"] == "optical_metasurfaces"
