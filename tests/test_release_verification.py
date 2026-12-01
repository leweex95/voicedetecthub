from pathlib import Path

from voicedetecthub.release import documented_limits, release_checklist, collect_release_metadata


def test_documented_limits_nonempty():
    limits = documented_limits()
    assert limits
    assert any("Kaggle" in limit for limit in limits)


def test_release_checklist_has_required_items():
    ids = {item["id"] for item in release_checklist()}
    assert "offline-tests" in ids
    assert "live-recovery" in ids
    assert "documented-limits" in ids


def test_collect_release_metadata():
    metadata = collect_release_metadata()
    assert metadata["package"] == "voicedetecthub"
    assert "python" in metadata


def test_release_verification_doc_exists():
    doc = Path("docs/release-verification.md")
    assert doc.is_file()
    assert "Live checks" in doc.read_text(encoding="utf-8")
