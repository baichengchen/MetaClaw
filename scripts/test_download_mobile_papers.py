"""Tests for downloader candidate ranking."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from download_mobile_papers import rank_candidates


class DownloadMobilePapersTests(unittest.TestCase):
    def test_public_pdfs_are_kept_even_when_proceedings_hint_exists(self) -> None:
        links = [
            "https://dl.acm.org/doi/10.1145/3680207",
            "https://example.org/papers/rfmagus.pdf",
            "https://example.org/program.pdf",
        ]
        candidates = rank_candidates("mobicom", 2025, links)
        urls = [item["url"] for item in candidates]

        self.assertIn("https://dl.acm.org/doi/epdf/10.1145/3680207", urls)
        self.assertIn("https://example.org/papers/rfmagus.pdf", urls)
        self.assertNotIn("https://example.org/program.pdf", urls)


if __name__ == "__main__":
    unittest.main()
