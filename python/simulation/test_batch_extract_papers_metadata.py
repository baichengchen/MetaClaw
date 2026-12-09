from pathlib import Path

from batch_extract_papers import _portable_paper_source


def test_portable_paper_source_retains_archive_context(tmp_path: Path) -> None:
    paper = tmp_path / "mobilePapers" / "NSDI" / "2024" / "paper.pdf"

    assert _portable_paper_source(paper) == "mobilePapers/NSDI/2024/paper.pdf"


def test_portable_paper_source_falls_back_to_basename(tmp_path: Path) -> None:
    paper = tmp_path / "private" / "paper.pdf"

    assert _portable_paper_source(paper) == "paper.pdf"
