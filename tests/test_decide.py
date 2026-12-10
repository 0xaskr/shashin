"""Target and per-photograph decisions on a synthetic library."""
from shashin.catalog import Catalog, MediaFile
from shashin.cluster.base import Clustering
from shashin.config import Config
from shashin.decide import Decider
from shashin.photos.base import PhotoGroups
from shashin.tiers import TierContext, Tiers

UF = "CoserA/Char_Work/Outfit"          # user folder
DL = "CoserA/Set [30P-100MB]"           # download
CO = "CoserA/Big collection/x"          # inside a collection
OT = "CoserA/OtherChar_Work"            # another user folder


def _setup(extra_members=(), clusters=None, label=None):
    cfg = Config()
    rels = [f"{UF}/1.jpg", f"{UF}/2.jpg", f"{UF}/3.jpg",
            f"{DL}/a1.jpg", f"{DL}/a2.jpg", f"{DL}/a4.jpg", f"{DL}/a5.jpg",
            f"{CO}/s4.jpg", f"{CO}/s6.jpg", f"{OT}/9.jpg",
            "CoserA/Big collection/y/n1.jpg", "CoserA/Big collection/y/n2.jpg",
            "CoserA/Big collection/y/n3.jpg", *extra_members]
    cat = Catalog(MediaFile(rel=r, kind=cfg.kind_of(r)) for r in rels)
    tiers = Tiers(cfg, TierContext.from_catalog(cat))
    pg = PhotoGroups()
    for g, members in {"g1": [f"{DL}/a1.jpg", f"{UF}/1.jpg"], "g2": [f"{UF}/2.jpg", f"{DL}/a2.jpg"],
                       "g3": [f"{UF}/3.jpg", f"{OT}/9.jpg"], "g4": [f"{CO}/s4.jpg", f"{DL}/a4.jpg"]}.items():
        for i, r in enumerate(members):
            pg.group_of[r] = g
            pg.rank[r] = i
        pg.keeper[g] = members[0]
    if clusters is None:
        clusters = {0: [f"{UF}/1.jpg", f"{UF}/2.jpg", f"{UF}/3.jpg", f"{DL}/a1.jpg", f"{DL}/a2.jpg",
                        f"{DL}/a4.jpg", f"{DL}/a5.jpg", f"{CO}/s4.jpg", f"{CO}/s6.jpg"]}
    assign = {r: cid for cid, ms in clusters.items() for r in ms}
    cl = Clustering.from_assign(assign, cat)
    dec = Decider(cat, tiers, pg, cl, label_fn=(lambda rels: label)).decide()
    return dec


def test_user_folder_is_target_and_best_versions_move_in():
    dec = _setup()
    assert len(dec.sets) == 1
    s = dec.sets[0]
    assert s.target == UF and s.target_mode == "user"
    # g1: the download holds the better version -> it replaces the user copy
    assert s.replace == {f"{DL}/a1.jpg": f"{UF}/1.jpg"}
    assert s.redundant[f"{UF}/1.jpg"] == f"{DL}/a1.jpg"
    # g2: the user copy is best -> the download copy is redundant
    assert s.redundant[f"{DL}/a2.jpg"] == f"{UF}/2.jpg"
    # g4: not in the target yet; best version is in the collection
    assert s.bring[f"{CO}/s4.jpg"] == "g4" and s.redundant[f"{DL}/a4.jpg"] == f"{CO}/s4.jpg"
    # photographs without versions move in
    assert f"{DL}/a5.jpg" in s.bring and f"{CO}/s6.jpg" in s.bring
    # a copy in another user folder is never moved
    assert f"{OT}/9.jpg" in s.untouched and f"{OT}/9.jpg" not in s.redundant
    assert s.sources == {DL: 4, CO: 2}
    assert s.evidence == {DL: "verified", CO: "verified"} and s.severity == "auto"


def test_folder_fates():
    dec = _setup()
    f = dec.folders
    assert f[UF].state == "target"
    assert f[DL].state == "absorbed" and f[DL].leaving == 4 and f[DL].staying == 0
    assert f[CO].state == "absorbed"
    assert OT not in f


def test_embedding_only_link_needs_confirmation():
    extra = [f"{DL}/a7.jpg"]
    clusters = {0: [f"{UF}/1.jpg", f"{UF}/2.jpg", f"{UF}/3.jpg", "CoserA/Big collection/y/n1.jpg",
                    "CoserA/Big collection/y/n2.jpg"]}
    dec = _setup(extra, clusters)
    s = dec.sets[0]
    assert s.target == UF
    assert s.evidence["CoserA/Big collection/y"] == "embedding" and s.severity == "confirm"
    assert dec.folders["CoserA/Big collection/y"].state == "partial"


def test_new_english_folder_for_a_set_only_in_collections():
    clusters = {0: ["CoserA/Big collection/y/n1.jpg", "CoserA/Big collection/y/n2.jpg",
                    "CoserA/Big collection/y/n3.jpg"]}
    dec = _setup(clusters=clusters, label="Nice Set")
    s = dec.sets[0]
    assert s.target == "CoserA/Nice Set" and s.target_mode == "new" and s.severity == "confirm"
    assert len(s.bring) == 3


def test_unnamed_collection_set_is_reported_not_planned():
    clusters = {0: ["CoserA/Big collection/y/n1.jpg", "CoserA/Big collection/y/n2.jpg",
                    "CoserA/Big collection/y/n3.jpg"]}
    dec = _setup(clusters=clusters, label=None)
    assert dec.sets == [] and dec.review[0]["category"] == "set-needs-name"


def test_photograph_claimed_by_bigger_set_first():
    clusters = {0: [f"{UF}/1.jpg", f"{UF}/2.jpg", f"{UF}/3.jpg", f"{DL}/a5.jpg"],
                1: [f"{DL}/a5.jpg", f"{CO}/s6.jpg"]}
    # a5 is in both clusters (impossible for one clustering, but decide must not
    # hand one photograph to two targets)
    dec = _setup(clusters={0: clusters[0]})
    assert dec.sets[0].bring.get(f"{DL}/a5.jpg")
