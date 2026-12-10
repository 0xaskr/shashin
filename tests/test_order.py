"""Synthetic unit tests for series-aware order analysis and renumbering.

Ported from the validated legacy tests (order sections of test_v3_core and the
album primitives of test_album_analysis) with synthetic set/coser names. No
library access: names, camera facts and timestamps are hand-built.
"""
import os
from datetime import datetime, timedelta

from shashin.config import Config
from shashin.order import (analyze, capture_blocks, composition_check, extract_number,
                           family_of, kendall_tau, natural_key, parse_exif,
                           real_capture_times, renumber, segment_positions, to_ranks)

BASE = datetime(2024, 1, 23, 10, 0, 0)


def ts(seconds, base=BASE):
    """EXIF-style timestamp 'YYYY:MM:DD HH:MM:SS'."""
    return (base + timedelta(seconds=seconds)).strftime("%Y:%m:%d %H:%M:%S")


def prefixed(indices, family="Set", start=1):
    """'001_Set_<idx>.jpg' ...: a running prefix in the given (current) order."""
    return [f"{start + k:03d}_{family}_{i}.jpg" for k, i in enumerate(indices)]


def idx_of(name):
    return int(os.path.splitext(name)[0].rsplit("_", 1)[1])


def browse(names):
    return sorted(names, key=natural_key)


def verdicts(res):
    return {d[0]: d[1] for d in res.decisions}


# ====================================================================== capture time
def test_batch_written_within_seconds_is_not_real():
    assert not real_capture_times([ts(i) for i in range(10)])


def test_bulk_134_files_in_60s_is_not_real():
    assert not real_capture_times([ts(int(i * 60 / 134)) for i in range(134)])


def test_real_shoot_is_real():
    assert real_capture_times([ts(60 * i) for i in range(10)])


def test_span_scales_with_count():
    assert not real_capture_times([ts(i) for i in range(100)])
    assert real_capture_times([ts(3 * i) for i in range(100)])


def test_mostly_undated_is_not_real():
    assert not real_capture_times([ts(60 * i) for i in range(5)] + [""] * 5)


def test_repeated_stamps_are_not_real():
    assert not real_capture_times([ts(600 * (i // 3)) for i in range(12)])


# ====================================================================== mechanical fixes
def test_lexicographic_order_is_fixed():
    names = prefixed(sorted(range(1, 13), key=str))     # 1,10,11,12,2,...,9
    r = analyze(names, {})
    assert r.decision == "fix"
    assert r.has_prefix
    assert [idx_of(n) for n in r.order] == list(range(1, 13))
    (_, verdict, _, _, why), = r.decisions
    assert (verdict, why) == ("fix", "lexicographic")


def test_reversed_order_is_fixed():
    names = prefixed(range(12, 0, -1))
    r = analyze(names, {})
    assert r.decision == "fix"
    assert [idx_of(n) for n in r.order] == list(range(1, 13))
    assert r.decisions[0][4] == "reversed"


def test_in_order_set_is_ok_and_returns_browse():
    names = prefixed(range(1, 11))
    r = analyze(list(reversed(names)), {})            # input order must not matter
    assert r.decision == "ok"
    assert r.order == names


# ====================================================================== gate
SHUFFLED = [2, 1, 4, 3, 6, 5, 8, 7, 10, 9]           # neither lexicographic nor reversed


def test_batch_exif_does_not_gate_a_reversed_set():
    names = prefixed(range(12, 0, -1))
    meta = {n: {"dt": ts(k)} for k, n in enumerate(names)}
    assert not real_capture_times([m["dt"] for m in meta.values()])
    r = analyze(names, meta)
    assert r.decision == "fix"
    (_, verdict, tau_cur, tau_idx, why), = r.decisions
    assert (verdict, why) == ("fix", "reversed")
    assert tau_cur is None and tau_idx is None       # times were not used as evidence


def test_batch_exif_with_unexplained_order_goes_to_review():
    names = prefixed(SHUFFLED)
    meta = {n: {"dt": ts(k)} for k, n in enumerate(names)}
    r = analyze(names, meta)
    assert r.decision == "review"
    assert r.order == browse(names)


def test_real_time_agreeing_with_current_order_gates():
    names = prefixed(SHUFFLED)
    meta = {n: {"dt": ts(60 * k)} for k, n in enumerate(names)}   # follows current order
    r = analyze(names, meta)
    assert r.decision == "gated"
    assert r.order == browse(names)
    (_, verdict, tau_cur, tau_idx, _), = r.decisions
    assert verdict == "gated"
    assert tau_cur == 1.0
    assert tau_idx < 0.9


def test_gate_wins_over_mechanical_reversal():
    names = prefixed(range(12, 0, -1))
    meta = {n: {"dt": ts(60 * k)} for k, n in enumerate(names)}   # real, follows current
    r = analyze(names, meta)
    assert r.decision == "gated"
    assert r.order == browse(names)


def test_index_confirmed_by_real_time_is_fixed():
    names = prefixed(SHUFFLED)
    meta = {n: {"dt": ts(60 * idx_of(n))} for n in names}         # follows the index
    r = analyze(names, meta)
    assert r.decision == "fix"
    assert r.decisions[0][4] == "index confirmed by capture time"
    assert [idx_of(n) for n in r.order] == list(range(1, 11))


# ====================================================================== series
MAIN = {"w": 6000, "h": 4000, "model": "ModelA"}         # 1.50 -> wide
PHONE = {"w": 3024, "h": 4032, "model": "ModelB"}        # 1.33 -> narrow


def test_camera_class_series_stay_contiguous_blocks():
    main = prefixed(range(10, 0, -1), start=1)           # 001..010, reversed
    phone = prefixed(range(1, 11), start=11)             # 011..020, in order
    meta = {n: dict(MAIN) for n in main}
    meta.update({n: dict(PHONE) for n in phone})
    r = analyze(phone + main, meta)
    assert r.decision == "fix"
    assert sorted(s[3] for s in r.series) == ["class", "class"]
    order = r.order
    assert set(order[:10]) == set(main)
    assert [idx_of(n) for n in order[:10]] == list(range(1, 11))
    assert order[10:] == phone
    # the classic mistake: one sort by index interleaves the series 1,1,2,2,...
    assert [idx_of(n) for n in order] != sorted(idx_of(n) for n in order)


def test_review_series_keeps_its_order_when_another_is_fixed():
    main = prefixed(range(10, 0, -1), start=1)
    phone = prefixed([2, 1, 3, 4, 5, 6, 7, 8, 10, 9], start=11)
    meta = {n: dict(MAIN) for n in main}
    meta.update({n: dict(PHONE) for n in phone})
    r = analyze(main + phone, meta)
    assert r.decision == "fix"
    v = verdicts(r)
    assert v["set|ModelA|wide"] == "fix"
    assert v["set|ModelB|narrow"] == "review"
    assert r.order[10:] == phone


def test_index_restart_runs_stay_separate():
    # 33 files in one shoot, then 26 from a later shoot saved in reverse,
    # then two stray extras that restart the index again.
    cover = "000_cover.jpg"
    run1 = [f"{k:03d}_Runs_{k}.jpg" for k in range(1, 34)]
    run2 = [f"{33 + j:03d}_Runs_{27 - j}.jpg" for j in range(1, 27)]
    extra = ["060_Runs_3.jpg", "061_Runs_4.jpg"]
    d1, d2 = datetime(2022, 9, 23, 10), datetime(2022, 10, 28, 14)
    meta = {n: {"dt": ts(60 * idx_of(n), d1)} for n in run1}
    meta.update({n: {"dt": ts(60 * idx_of(n), d2)} for n in run2})
    r = analyze(list(reversed([cover] + run1 + run2 + extra)), meta)
    assert [(s[0], s[1], s[2], s[3]) for s in r.series] == [
        ("runs|run1", 33, "2022:09:23", "run"),
        ("runs|run2", 26, "2022:10:28", "run")]
    assert r.decision == "fix"
    assert verdicts(r) == {"runs|run1": "ok", "runs|run2": "fix"}
    assert r.order == [cover] + run1 + sorted(run2, key=idx_of) + extra


def test_ambiguous_duplicates_leave_order_unchanged():
    names = [f"Set_{i}.jpg" for i in range(1, 6)] + [f"Set ({i}).jpg" for i in range(1, 6)]
    meta = {n: {"w": 4000, "h": 6000, "model": "ModelA"} for n in names}
    r = analyze(names, meta)
    assert r.decision == "ambiguous"
    assert r.order == browse(names)
    assert r.notes


def test_ambiguous_prefixed_interleaved_duplicates():
    names = [f"{k:03d}_Set_{(k + 1) // 2}.jpg" for k in range(1, 11)]   # 1,1,2,2,...
    r = analyze(names, {})
    assert r.decision == "ambiguous"
    assert r.order == names


def test_loose_files_keep_before_and_after_position():
    cover, poster = "000_cover.jpg", "013_poster.jpg"
    body = prefixed(sorted(range(1, 13), key=str), start=1)
    r = analyze([poster] + body + [cover], {})
    assert r.decision == "fix"
    assert r.order[0] == cover
    assert r.order[-1] == poster
    assert [idx_of(n) for n in r.order[1:-1]] == list(range(1, 13))


def test_only_loose_files_is_ok():
    names = ["cover.jpg", "poster.jpg", "back.jpg"]
    r = analyze(names, {})
    assert (r.decision, r.order) == ("ok", browse(names))


def test_empty_folder():
    r = analyze([], {})
    assert (r.decision, r.order, r.series) == ("ok", [], [])


def test_analyze_uses_config_order_thresholds():
    names = prefixed(range(12, 0, -1))
    meta = {n: {"dt": ts(60 * k)} for k, n in enumerate(names)}
    assert analyze(names, meta, Config()).decision == "gated"
    assert analyze(names, meta, Config()).decision == analyze(names, meta).decision


# ====================================================================== album primitives
def test_to_ranks():
    assert to_ranks([1, 2, 3]) == [0, 1, 2]
    assert to_ranks([5, 3, 5, 1]) == [2, 1, 2, 0]
    assert to_ranks([7, 7, 7]) == [0, 0, 0]


def test_kendall_tau():
    assert kendall_tau([0, 1, 2, 3], [0, 1, 2, 3]) == 1.0
    assert kendall_tau([0, 1, 2, 3], [3, 2, 1, 0]) == -1.0
    assert kendall_tau([0, 1, 2, 3], [1, 0, 2, 3]) == 4 / 6
    assert kendall_tau([0, 1, 2], [5, 5, 5]) == 1.0
    assert kendall_tau([0], [0]) == 1.0


def test_extract_number():
    assert extract_number("01_Alpha_Two_1") == (1, "leading")
    assert extract_number("7") == (7, "bare")
    assert extract_number("Alpha Beta (14)") == (14, "parenthesised")
    assert extract_number("Outfit_14") == (14, "trailing")
    assert extract_number("Outfit_38_v1") == (38, "trailing")
    assert extract_number("Outfit_23_v2") == (23, "trailing")
    assert extract_number("DSC_cover") == (None, "none")


def test_family_of():
    assert family_of("Outfit_37") == "Outfit"
    assert family_of("Outfit_23_v1") == "Outfit"
    assert family_of("Alpha Beta (14)") == "Alpha Beta"
    assert family_of("01:2_01") == ""


def test_natural_key():
    assert sorted(["10.jpg", "9.jpg", "1.jpg"], key=natural_key) == ["1.jpg", "9.jpg", "10.jpg"]


def test_segment_and_composition():
    concatenated = list(range(1, 41)) + list(range(1, 26)) + list(range(1, 24))
    segs = segment_positions(concatenated)
    assert len(segs) == 3
    comp, longs = composition_check(concatenated, segs)
    assert comp and len(longs) == 3
    two = list(range(1, 60)) + list(range(1, 31))
    assert composition_check(two, segment_positions(two))[0]
    ordered = list(range(1, 60))
    assert not composition_check(ordered, segment_positions(ordered))[0]
    shuffled = [5, 1, 8, 3, 7, 2, 6, 4, 12, 9, 15, 11, 14, 10, 13, 20, 16, 19, 17, 18]
    assert not composition_check(shuffled, segment_positions(shuffled))[0]
    stray = list(range(1, 30)) + [1] + list(range(30, 40))
    assert not composition_check(stray, segment_positions(stray))[0]


def test_capture_blocks_and_exif_parse():
    t = lambda y, m, d: datetime(y, m, d, 12, 0, 0)  # noqa: E731
    pairs = [(t(2023, 9, 10), 0), (t(2023, 9, 11), 1), (t(2023, 9, 12), 2),
             (t(2024, 2, 1), 3), (t(2024, 2, 2), 4)]
    assert [sorted(b) for b in capture_blocks(pairs)] == [[0, 1, 2], [3, 4]]
    assert len(capture_blocks([(t(2023, 9, 10), 0), (t(2023, 9, 20), 1)])) == 1
    assert parse_exif("2023:09:12 10:11:40") == datetime(2023, 9, 12, 10, 11, 40)
    assert parse_exif("not a date") is None


# ====================================================================== renumbering
def test_renumber_default_three_digits_and_prefix_strip():
    order = ["0003_Alpha_3.jpg", "0002_Alpha_2.jpg", "0001_Alpha_1.jpg"]
    assert renumber(order) == {"0003_Alpha_3.jpg": "001_Alpha_3.jpg",
                               "0002_Alpha_2.jpg": "002_Alpha_2.jpg",
                               "0001_Alpha_1.jpg": "003_Alpha_1.jpg"}


def test_renumber_digits_and_no_strip():
    order = ["0004_Alpha_4.jpg", "0005_Alpha_5.jpg"]
    assert renumber(order, 2) == {"0004_Alpha_4.jpg": "01_Alpha_4.jpg",
                                  "0005_Alpha_5.jpg": "02_Alpha_5.jpg"}
    assert renumber(order, 2, strip_prefix=False) == {"0004_Alpha_4.jpg": "01_0004_Alpha_4.jpg",
                                                      "0005_Alpha_5.jpg": "02_0005_Alpha_5.jpg"}


def test_renumber_width_grows_past_digits():
    order = [f"{i:04d}_Alpha_{i}.jpg" for i in range(1, 1001)]
    out = renumber(order, 3)
    assert out[order[0]] == "0001_Alpha_1.jpg"
    assert out[order[-1]] == "1000_Alpha_1000.jpg"


def test_renumber_keeps_extension_and_outer_path_stem():
    out = renumber(["Sub/dir/Image.JPEG"], 3)
    assert out["Sub/dir/Image.JPEG"] == "001_Image.JPEG"
