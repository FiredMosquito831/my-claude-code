"""F-DB-9: the measured candidate indexes stay out of production.

The owner-held measurement (2026-12-24, on a bounded 100k-row subset copy in
scratch, deleted in the same run) built four candidate indexes and measured
them with the product's own queries: the 7b cost-panel covering index and
three origin covering indexes. They are owner-held decisions and no production
index may be added, so their names and definitions may not appear anywhere in
the product's source -- not as DDL, not as a constant, not as a hint.
"""

from pathlib import Path

# Fragments, so this file itself never spells a full definition it forbids.
_HELD_INDEXES = (
    "idx_requests_" + "cost_v1",
    "idx_requests_" + "origin_cover_v1",
    "idx_requests_" + "origin_folder_v1",
    "idx_requests_" + "origin_wide_v1",
)


def test_the_held_candidate_indexes_are_not_in_the_product() -> None:
    root = Path(__file__).resolve().parents[2]
    offenders: list[str] = []
    for path in (root / "src").rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        offenders.extend(
            f"{path.relative_to(root)}: {name}"
            for name in _HELD_INDEXES
            if name in text
        )
    assert not offenders, offenders
    # And no CREATE INDEX statement in the product names a cost or origin
    # covering index that was not already shipped before the measurement.
    source = (root / "src" / "my_claude_code" / "core" / "request_log.py").read_text(
        encoding="utf-8"
    )
    for name in _HELD_INDEXES:
        assert f"CREATE INDEX IF NOT EXISTS {name}" not in source
