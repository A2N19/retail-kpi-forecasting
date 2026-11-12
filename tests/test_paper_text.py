"""Regression guard: no text of main.tex is hidden by % comments, lost, or accidentally duplicated in main.pdf."""

import sys
from pathlib import Path

import pytest

PAPER = Path(__file__).resolve().parents[1] / "paper"
sys.path.insert(0, str(PAPER))


@pytest.mark.skipif(not (PAPER / "main.pdf").exists(), reason="paper PDF not built")
def test_pdf_text_matches_tex():
    import check_text
    if (PAPER / "main.pdf").stat().st_mtime < (PAPER / "main.tex").stat().st_mtime:
        pytest.skip("main.pdf is older than main.tex; rebuild the PDF first")
    assert check_text.main() == 0


def test_submission_markers_are_found_and_clean_text_passes():
    import check_text
    clean = [r"\newcommand{\CHECK}[1][]{\textcolor{red}{x}}", r"\begin{document}", "Plain text. % \CHECK in a comment",
             r"\section*{Acknowledgments}", "Thanks.", r"\bibliographystyle{IEEEtran}"]
    assert check_text.submission_markers(clean, "plain pdf text") == []
    dirty = clean[:4] + [r"Used Claude \CHECK[: versions]. {\color{red} text}", r"\bibliographystyle{IEEEtran}"]
    found = check_text.submission_markers(dirty, "tail [CHECK: versions] end")
    assert any("unresolved marker" in f for f in found) and any(f.startswith("PDF:") for f in found)
    assert check_text.submission_markers(clean[:4] + [r"{\color{red} text}"], "")[0].endswith("{\color{red} text}")
