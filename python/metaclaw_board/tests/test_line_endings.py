"""The package's text files end their lines with LF, as the repository stores them (.gitattributes: eol=lf).

A file written with CRLF on Windows would be stored with CRLF by a commit that bypasses the Git filter
(`git hash-object --no-filters`), so the working tree is kept in the stored form.
"""
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1]
GENERATED = {"__pycache__", ".pytest_cache"}


def test_package_text_files_use_lf():
    checked, offenders = 0, []
    for path in sorted(PACKAGE.rglob("*")):
        if not path.is_file() or GENERATED & set(path.relative_to(PACKAGE).parts):
            continue
        data = path.read_bytes()
        if b"\0" in data:
            continue
        checked += 1
        if b"\r" in data:
            offenders.append(path.relative_to(PACKAGE).as_posix())
    assert checked > 50, "the package was not found where this test looks"
    assert offenders == [], f"carriage returns in: {offenders}"
