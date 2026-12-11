"""Round-3: resolve.csv precedence (owner-approved residual clustering fixes)."""
import os

from test_builder_lib import (DL, UF, UF2, make_cat, make_cfg, make_clusters,
                              make_groups, make_tiers)
from shashin.decide import Decider, Resolve
from shashin import paths as P


def _decide(cfg, cat, pg, clusters, resolve=None, affinity=None, label=None):
    from shashin.tiers import TierContext, Tiers
    tiers = Tiers(cfg, TierContext.from_catalog(cat))
    cl = make_clusters(clusters, cat)
    return Decider(cat, tiers, pg, cl, label_fn=(lambda rels: label),
                   resolve=resolve, affinity=affinity).decide()


def _scenario(tmp_path):
    rows = {UF + "/1.jpg": {"hash": "u1"}, UF + "/2.jpg": {"hash": "u2"},
            UF + "/3.jpg": {"hash": "u3"},
            UF2 + "/x.jpg": {"hash": "x"},
            DL + "/a.jpg": {"hash": "a"}, DL + "/b.jpg": {"hash": "b"}}
    cfg = make_cfg(tmp_path)
    cat = make_cat(cfg, rows)
    pg = make_groups({})
    clusters = {0: [UF + "/1.jpg", UF + "/2.jpg", UF + "/3.jpg",
                    DL + "/a.jpg", DL + "/b.jpg"]}
    return cfg, cat, pg, clusters


def _resolve(verdict, final=UF2, evidence="names and capture dates match"):
    return Resolve(rows={(P.key(DL), "0"): {
        "source_folder": DL, "cluster": "0", "n": "2", "cluster_target": UF,
        "final_target": final, "verdict": verdict, "prob": "0.93",
        "second_target": UF, "second_prob": "0.31", "evidence": evidence}})


def test_resolve_auto_retargets_a_part_into_another_user_folder(tmp_path):
    cfg, cat, pg, clusters = _scenario(tmp_path)
    dec = _decide(cfg, cat, pg, clusters, resolve=_resolve("auto"))
    by_target = {d.target: d for d in dec.sets}
    assert UF in by_target and UF2 in by_target
    part = by_target[UF2]
    assert part.severity == "auto"
    assert len(part.bring) == 2               # the two download photographs moved here
    assert dec.resolve_stats["parts"] == {"auto": 1}


def test_resolve_confirm_moves_but_needs_confirmation(tmp_path):
    cfg, cat, pg, clusters = _scenario(tmp_path)
    dec = _decide(cfg, cat, pg, clusters, resolve=_resolve("confirm"))
    part = {d.target: d for d in dec.sets}[UF2]
    assert part.severity == "confirm"
    assert len(part.bring) == 2


def test_resolve_stay_keeps_the_part_and_reviews_it(tmp_path):
    cfg, cat, pg, clusters = _scenario(tmp_path)
    dec = _decide(cfg, cat, pg, clusters, resolve=_resolve("stay"))
    d = dec.sets[0]
    assert d.target == UF
    assert DL + "/a.jpg" not in d.bring and DL + "/b.jpg" not in d.bring
    items = [r for r in dec.review if r["category"] == "weak-set-match"]
    assert items and "names and capture dates" in items[0]["data"]["evidence"]
    assert dec.resolve_stats["parts"] == {"stay": 1}


def test_resolve_new_builds_a_new_folder(tmp_path):
    cfg, cat, pg, clusters = _scenario(tmp_path)
    dec = _decide(cfg, cat, pg, clusters, resolve=_resolve("new", final=""), label="Resolved Set")
    part = [d for d in dec.sets if d.target_mode == "new"]
    assert part and part[0].target.startswith("CoserA/Resolved Set")
    assert part[0].severity == "confirm"


def test_resolve_takes_precedence_over_pair_affinity(tmp_path):
    cfg, cat, pg, clusters = _scenario(tmp_path)
    from shashin.decide import Affinity
    aff = Affinity(tau=0.96)
    aff.pairs[(P.key(DL), "0", P.key(UF))] = {
        "source_folder": DL, "cluster": "0", "target_folder": UF, "verdict": "weak",
        "score": "0.4", "threshold": "0.9", "second_target": UF2}
    dec = _decide(cfg, cat, pg, clusters, resolve=_resolve("auto"), affinity=aff)
    part = {d.target: d for d in dec.sets}[UF2]
    assert len(part.bring) == 2               # resolve wins over the weak pair row
    assert not dec.affinity_stats.get("pair", {}).get("weak")


def test_resolve_csv_is_read_with_its_schema(tmp_path):
    p = tmp_path / "resolve.csv"
    p.write_text("source_folder,cluster,n,cluster_target,final_target,verdict,prob,"
                 "second_target,second_prob,evidence\n"
                 f"{DL},0,2,{UF},{UF2},auto,0.93,{UF},0.31,names match\n",
                 encoding="utf-8")
    res = Resolve.load(str(p))
    row = res.rows[(P.key(DL), "0")]
    assert row["final_target"] == UF2 and row["verdict"] == "auto"
    assert row["evidence"] == "names match"


def test_an_unusable_row_leaves_the_part_and_reviews_it(tmp_path):
    cfg, cat, pg, clusters = _scenario(tmp_path)
    dec = _decide(cfg, cat, pg, clusters, resolve=_resolve("auto", final=""))
    d = dec.sets[0]
    assert d.target == UF
    assert DL + "/a.jpg" not in d.bring            # the part stays where it is
    items = [r for r in dec.review if r["category"] == "resolve-unusable"]
    assert items and items[0]["data"]["reason"] == "final-target-missing"
    stats = dec.resolve_stats
    assert stats["parts"] == {} and stats["unusable"]["final-target-missing"]["parts"] == 1
    assert stats["unusable_images"] == 2


def test_resolve_stay_still_quarantines_a_lower_version(tmp_path):
    rows = {UF + "/1.jpg": {"hash": "u1"}, UF + "/2.jpg": {"hash": "u2"},
            UF + "/3.jpg": {"hash": "u3"},
            UF2 + "/x.jpg": {"hash": "x"},
            DL + "/a.jpg": {"hash": "a1"}, DL + "/a_dup.jpg": {"hash": "a2"}}
    cfg = make_cfg(tmp_path)
    cat = make_cat(cfg, rows)
    pg = make_groups({"g1": [DL + "/a.jpg", DL + "/a_dup.jpg"]})
    clusters = {0: [UF + "/1.jpg", UF + "/2.jpg", UF + "/3.jpg",
                    DL + "/a.jpg", DL + "/a_dup.jpg"]}
    from shashin.plan.builder import build
    from shashin.plan.simulate import simulate
    tiers = make_tiers(cfg, cat)
    cl = make_clusters(clusters, cat)
    dec = Decider(cat, tiers, pg, cl, label_fn=lambda rels: None,
                  resolve=_resolve("stay")).decide()
    plan = build(cfg, cat, tiers, dec, pg, clustering=cl)
    sim = simulate(plan, cat)
    places = sorted(sim.final_of(r)[0] for r in (DL + "/a.jpg", DL + "/a_dup.jpg"))
    assert places == ["lib", "quar"]                  # one version stays
    assert not sim.refused


def test_an_uncovered_row_falls_back_to_the_affinity_gate(tmp_path):
    cfg, cat, pg, clusters = _scenario(tmp_path)
    res = Resolve(rows={(P.key("CoserA/Nowhere"), "0"): {
        "source_folder": "CoserA/Nowhere", "cluster": "0", "verdict": "auto",
        "final_target": UF2}})
    dec = _decide(cfg, cat, pg, clusters, resolve=res)
    assert dec.resolve_stats["applied_parts"] == 0
    assert dec.resolve_stats["uncovered"]["parts"] == 1
    # today's behaviour (target UF) still moves the download photographs
    assert len(dec.sets[0].bring) == 2
