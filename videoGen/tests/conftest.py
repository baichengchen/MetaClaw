"""Keep the component's pytest scratch parent available in a fresh checkout."""
from pathlib import Path


def pytest_configure():
    # Pytest creates its basetemp itself, but requires the parent to exist.
    (Path(__file__).resolve().parents[1] / "tmp").mkdir(exist_ok=True)
