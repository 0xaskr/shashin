"""Core PhotoGroups storage: new optional columns round-trip, old files still load."""
from shashin.photos.base import PhotoGroups


def _groups():
    pg = PhotoGroups()
    pg.group_of = {"A/1.jpg": "g1", "B/1.jpg": "g1", "C/2.jpg": "g2"}
    pg.keeper = {"g1": "A/1.jpg", "g2": "C/2.jpg"}
    pg.rank = {"A/1.jpg": 0, "B/1.jpg": 1, "C/2.jpg": 0}
    pg.kept_apart = [{"a": "A/1.jpg", "b": "D/1.jpg", "relation": "edit", "why": "retouched"}]
    pg.confirm = {"g1"}
    pg.ranked_by = {"B/1.jpg": "pixels"}
    pg.fingerprint = {"A/1.jpg": "10:abc", "B/1.jpg": "8:"}
    pg.conflicts = [{"a": "B/1.jpg", "b": "D/1.jpg", "relation": "edit", "why": "joins a kept-apart pair"}]
    return pg


def test_round_trip_keeps_the_optional_facts(tmp_path):
    _groups().save(str(tmp_path))
    back = PhotoGroups.load(str(tmp_path))
    assert back.keeper == {"g1": "A/1.jpg", "g2": "C/2.jpg"}
    assert back.confirm == {"g1"} and back.needs_confirm("B/1.jpg") and not back.needs_confirm("C/2.jpg")
    assert back.ranked_by == {"B/1.jpg": "pixels"}
    assert back.fingerprint == {"A/1.jpg": "10:abc", "B/1.jpg": "8:"}
    assert back.conflicts[0]["why"] == "joins a kept-apart pair"
    assert back.kept_apart[0]["relation"] == "edit"


def test_old_files_without_optional_columns_still_load(tmp_path):
    (tmp_path / "groups.csv").write_text(
        "rel,group,keeper,rank\nA/1.jpg,g1,1,0\nB/1.jpg,g1,0,1\n", encoding="utf-8")
    back = PhotoGroups.load(str(tmp_path))
    assert back.keeper == {"g1": "A/1.jpg"} and back.rank == {"A/1.jpg": 0, "B/1.jpg": 1}
    assert back.confirm == set() and back.ranked_by == {} and back.fingerprint == {}
    assert back.kept_apart == [] and back.conflicts == []
    assert not back.needs_confirm("A/1.jpg") and not back.needs_confirm("missing.jpg")
