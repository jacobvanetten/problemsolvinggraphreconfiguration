import pytest
from pydantic import ValidationError

from signedgraph import Node
from signedgraph.claims import (
    Claim,
    build_graph,
    check_passages,
    claims_dataframe,
    claims_for_edge,
    claims_from_dataframe,
    conflicts,
    normalise_text,
    rename_nodes,
)

PAPER = "Smith 2020"
DOCS = {
    PAPER: "In the district, larger harvests\n  pushed \u201cmaize prices\u201d down within the season.",
    "expert elicitation, E07, 2027-01": "E07: when the price falls, people eat better.",
}


def _c(s="crop_yield", t="food_price", sign=-1, passage="larger harvests pushed \"maize prices\" down",
       origin="literature", citation=PAPER, **kw):
    return Claim(source=s, target=t, sign=sign, passage=passage, origin=origin, citation=citation, **kw)


def test_claim_validation():
    with pytest.raises(ValidationError):
        _c(origin="rumour")
    with pytest.raises(ValidationError):
        _c(delay=-1)
    with pytest.raises(ValidationError):
        _c(passage="")


def test_normalise_text():
    assert normalise_text(" a\n\t b \u201cc\u201d \u2014 d ") == 'a b "c" - d'


def test_check_passages():
    checks = check_passages(
        [
            _c(),
            _c(passage="harvests raised prices"),
            _c(citation="Unknown 1999"),
            _c(citation=None),
            _c("food_price", "hunger", passage="people eat better", origin="expert",
               citation="expert elicitation, E07, 2027-01"),
        ],
        DOCS,
    )
    assert [c.status for c in checks] == ["verified", "not_found", "no_document", "no_document", "verified"]


def test_build_graph_one_edge_per_pair_best_origin_first():
    claims = [
        _c(origin="hypothesis", citation="our guess", passage="z"),
        _c(origin="expert", citation="expert elicitation, E07, 2027-01", passage="y", delay=2),
        _c(delay=0),
        _c(citation="Jones 2019", passage="x", delay=1),
    ]
    g = build_graph(claims, time_unit="season")
    [e] = g.edges
    # Literature beats expert beats hypothesis; ties broken by citation.
    assert (e.origin, e.citation) == ("literature", "Jones 2019")
    assert e.delay == 1  # lower median of 2, 0, 1
    assert g.time_unit == "season"
    assert [c.origin for c in claims_for_edge(claims, "crop_yield", "food_price")] == [
        "literature", "literature", "expert", "hypothesis"
    ]


def test_build_graph_defaults_and_nodes():
    g = build_graph([_c()], nodes=[Node(id="crop_yield", kind="supply")])
    assert g.edge("crop_yield", "food_price").delay == 0
    assert [(n.id, n.kind) for n in g.nodes] == [("crop_yield", "supply"), ("food_price", None)]


def test_conflicts_must_be_resolved():
    claims = [_c(), _c(sign=1, citation="Lee 2021", passage="in thin markets prices rose", context="thin markets")]
    [conf] = conflicts(claims)
    assert (conf.source, conf.target, len(conf.positive), len(conf.negative)) == ("crop_yield", "food_price", 1, 1)
    with pytest.raises(ValueError, match="crop_yield->food_price"):
        build_graph(claims)
    assert build_graph(claims, resolutions={("crop_yield", "food_price"): -1}).edge("crop_yield", "food_price").sign == -1
    assert build_graph(claims, resolutions={("crop_yield", "food_price"): "drop"}).edges == ()


def test_rename_merges_synonyms_and_rejects_self_loops():
    claims = [_c(t="maize_price"), _c(t="grain_price", citation="Jones 2019")]
    merged = rename_nodes(claims, {"maize_price": "food_price", "grain_price": "food_price"})
    assert {c.key for c in merged} == {("crop_yield", "food_price")}
    assert len(build_graph(merged).edges) == 1
    with pytest.raises(ValueError, match="self-loop"):
        rename_nodes(claims, {"maize_price": "crop_yield"})


def test_dataframe_round_trip():
    claims = (_c(delay=2, context="dry years"), _c("food_price", "hunger", sign=1, origin="expert"))
    assert claims_from_dataframe(claims_dataframe(claims)) == claims
