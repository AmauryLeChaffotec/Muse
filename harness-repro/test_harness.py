"""Unit tests for the harness (fake model, no LLM needed)."""
from pathlib import Path

from harness import Harness, deterministic_cleanup, missing, score

TASK = {
    "id": "t1",
    "filename": "rapport.md",
    "topic": "les ventes",
    "sections": ["# Rapport", "## Résumé", "## Conclusion"],
    "facts": ["42", "hausse"],
    "min_words": 10,
    "max_words": 80,
}
GOOD = (
    "# Rapport\n\n## Résumé\n\nLes ventes atteignent 42 unités, en hausse nette "
    "sur le trimestre écoulé grâce au nouveau canal.\n\n## Conclusion\n\n"
    "La tendance est positive et durable.\n\nFIN"
)


def test_score_good_document_all_pass():
    s = score(TASK, "rapport.md", GOOD)
    assert s.all_pass and s.passed == 6


def test_score_wrong_filename_fails_only_that_criterion():
    s = score(TASK, "output.md", GOOD)
    assert not s.criteria["exact_filename"]
    assert s.passed == 5


def test_missing_reports_sections_and_marker():
    problems = missing(TASK, "rapport.md", "# Rapport\n\ntexte 42 hausse")
    assert any("sections manquantes" in p for p in problems)
    assert any("FIN" in p for p in problems)


def test_deterministic_cleanup_strips_fence_and_preamble():
    raw = "Voici le document :\n```markdown\n# Rapport\n\n##Résumé\n\ntexte\n```"
    cleaned = deterministic_cleanup(raw)
    assert cleaned.startswith("# Rapport")
    assert "## Résumé" in cleaned
    assert "```" not in cleaned


def test_baseline_uses_model_filename(tmp_path: Path):
    harness = Harness(lambda p: f"FILENAME: autre.md\n{GOOD}", "baseline")
    row = harness.run(TASK, tmp_path)
    assert row["filename"] == "autre.md"
    assert not row["criteria"]["exact_filename"]
    assert (tmp_path / "autre.md").exists()


def test_placement_forces_exact_filename(tmp_path: Path):
    harness = Harness(lambda p: f"FILENAME: autre.md\n{GOOD}", "placement")
    row = harness.run(TASK, tmp_path)
    assert row["filename"] == "rapport.md"
    assert row["all_pass"]
    assert (tmp_path / "rapport.md").exists()


def test_review_gate_retries_and_keeps_better(tmp_path: Path):
    drafts = iter(["# Rapport\n\nbrouillon incomplet", GOOD])
    harness = Harness(lambda p: next(drafts), "review")
    row = harness.run(TASK, tmp_path)
    assert row["model_calls"] == 2
    assert row["all_pass"]


def test_review_gate_no_retry_when_already_good(tmp_path: Path):
    harness = Harness(lambda p: GOOD, "review")
    row = harness.run(TASK, tmp_path)
    assert row["model_calls"] == 1
    assert row["all_pass"]


def test_evolved_cleanup_canonicalises_and_strips_placeholders(tmp_path: Path):
    raw = (
        "# RAPPORT\n\n## Resume\n\n42 unités en hausse. [Nom]\n\n"
        "## Conclusion\n\nTexte final sans marqueur."
    )
    harness = Harness(lambda p: raw, "evolved")
    row = harness.run(TASK, tmp_path)
    assert row["filename"] == "rapport.md"
    assert "## Résumé" in row["content"]
    assert "[" not in row["content"]
    assert row["content"].strip().endswith("FIN")
    assert row["all_pass"]
