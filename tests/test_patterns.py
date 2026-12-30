import re

import pytest

from signedgraph import NetEffect, Node, SignedEdge, SignedGraph, seeded_toy_graph, toy_graph
from signedgraph.edits import apply_edits, evaluate_edits
from signedgraph.patterns import LIBRARY, Match, compile_remedy, find_patterns, get_pattern

GOALS = {
    ("improved_seed", "adopter_income"): NetEffect.POSITIVE,
    ("improved_seed", "consumer_welfare"): NetEffect.POSITIVE,
    ("improved_seed", "farm_income"): NetEffect.POSITIVE,
}


def _graph(*edges):
    ids = sorted({x for s, t, _ in edges for x in (s, t)})
    return SignedGraph(
        nodes=tuple(Node(id=i) for i in ids),
        edges=tuple(SignedEdge(source=s, target=t, sign=sg, passage=f"{s} {t}") for s, t, sg in edges),
    )


@pytest.fixture
def g():
    return seeded_toy_graph()


def _match(g, supply, producer_return):
    [m] = [m for m in find_patterns(g) if m.roles["supply"] == supply and m.roles["producer_return"] == producer_return]
    return m


def test_library_integrity():
    ids = [p.id for p in LIBRARY]
    assert len(ids) == len(set(ids)) == 4
    for p in LIBRARY:
        assert p.sources and p.remedies
        assert {e.source for e in p.motif.edges} | {e.target for e in p.motif.edges} == set(p.motif.roles)
        for r in p.remedies:
            dummy = Match(pattern_id=p.id, roles={role: f"n_{role}" for role in p.motif.roles})
            edits = compile_remedy(dummy, r.id, **{k: 1 if k == "extra" else "n_x" for k in r.params})
            assert not re.search(r"\{\w+\}", repr(edits)), (p.id, r.id)


def test_treadmill_matches_in_toy_graphs(g):
    assert [tuple(m.roles.values()) for m in find_patterns(g)] == [
        ("crop_yield", "food_price", "adopter_price"),
        ("crop_yield", "food_price", "farm_income"),
        ("premium_supply", "premium_price", "adopter_price"),
    ]
    assert [m.roles["producer_return"] for m in find_patterns(toy_graph())] == ["farm_income"]


def test_kinds_are_required_for_typed_roles():
    untyped = _graph(("s", "p", -1), ("p", "i", 1))
    assert find_patterns(untyped) == []


def test_one_price_floor_is_not_enough_two_are(g):
    premium = _match(g, "premium_supply", "adopter_price")
    bulk = _match(g, "crop_yield", "adopter_price")
    one = evaluate_edits(g, compile_remedy(premium, "price_floor"), GOALS)
    assert one.goals[0].after is NetEffect.MIXED
    two = evaluate_edits(g, compile_remedy(premium, "price_floor") + compile_remedy(bulk, "price_floor"), GOALS)
    adopters = two.goals[0]
    assert adopters.after is NetEffect.POSITIVE
    assert [(s.time, s.effect, s.n_paths) for s in adopters.after_timeline] == [(1, NetEffect.POSITIVE, 2)]
    assert two.goals[1].met_after and not two.goals[2].met_after  # consumers yes, farmers no


def test_exclusivity_delays_only_the_premium_route(g):
    edits = compile_remedy(_match(g, "premium_supply", "adopter_price"), "exclusivity", driver="seed_adoption")
    assert edits == [{"op": "delay_edge", "source": "seed_adoption", "target": "premium_supply", "extra": 4}]
    adopters = evaluate_edits(g, edits, GOALS).goals[0]
    assert [(s.time, s.effect, s.n_paths) for s in adopters.after_timeline] == [
        (1, NetEffect.POSITIVE, 2), (2, NetEffect.MIXED, 3), (6, NetEffect.MIXED, 4)]


def test_supply_management_closes_a_balancing_loop(g):
    edits = compile_remedy(_match(g, "premium_supply", "adopter_price"), "supply_management", driver="seed_adoption")
    report = evaluate_edits(g, edits, GOALS)
    assert [(c.nodes, c.polarity.value) for c in report.cycles_added] == [
        (("premium_price", "seed_adoption", "premium_supply"), "balancing")]
    added = apply_edits(g, edits).edge("premium_price", "seed_adoption")
    assert (added.origin, added.citation) == ("hypothesis", "pattern library: treadmill/supply_management")
    assert added.passage == get_pattern("treadmill").remedy("supply_management").description


def test_value_addition_adds_a_route_around_the_price(g):
    edits = compile_remedy(_match(g, "premium_supply", "adopter_price"), "value_addition")
    after = apply_edits(g, edits)
    node = {n.id: n for n in after.nodes}["premium_supply_processing"]
    assert node.kind == "processing"
    adopters = evaluate_edits(g, edits, GOALS).goals[0]
    assert adopters.after_timeline[-1].n_paths == 5


def test_new_market_helps_farmers_but_not_consumers(g):
    report = evaluate_edits(g, compile_remedy(_match(g, "crop_yield", "farm_income"), "new_market"), GOALS)
    _, consumers, farmers = report.goals
    assert (farmers.before, farmers.after) == (NetEffect.NEGATIVE, NetEffect.POSITIVE)
    assert (consumers.before, consumers.after) == (NetEffect.POSITIVE, NetEffect.MIXED)
    assert len(report.cycles_removed) == len(report.cycles_added) == 2  # both baseline loops flip


def test_remedy_equals_hand_written_edits(g):
    m = _match(g, "premium_supply", "adopter_price")
    hand = [{"op": "remove_edge", "source": "premium_price", "target": "adopter_price"}]
    assert compile_remedy(m, "price_floor") == hand
    assert evaluate_edits(g, compile_remedy(m, "price_floor"), GOALS) == evaluate_edits(g, hand, GOALS)


def test_remedy_errors(g):
    m = _match(g, "premium_supply", "adopter_price")
    with pytest.raises(ValueError, match="driver"):
        compile_remedy(m, "exclusivity")
    with pytest.raises(KeyError):
        compile_remedy(m, "magic")
    with pytest.raises(KeyError):
        get_pattern("nope")
    with pytest.raises(KeyError):  # driver is not a parent of the supply
        apply_edits(g, compile_remedy(m, "exclusivity", driver="rainfall"))


def test_fixes_that_fail():
    g = _graph(("problem", "fix", 1), ("fix", "problem", -1), ("fix", "side_effect", 1), ("side_effect", "problem", 1))
    [m] = [m for m in find_patterns(g) if m.pattern_id == "fixes_that_fail"]
    assert m.roles == {"problem": "problem", "fix": "fix", "side_effect": "side_effect"}
    goal = {("fix", "problem"): NetEffect.NEGATIVE}
    cut = evaluate_edits(g, compile_remedy(m, "mitigate_side_effect"), goal)
    assert (cut.goals[0].before, cut.goals[0].after) == (NetEffect.MIXED, NetEffect.NEGATIVE)
    assert [(c.nodes, c.polarity.value) for c in cut.cycles_removed] == [
        (("fix", "side_effect", "problem"), "reinforcing")]
    counter = evaluate_edits(g, compile_remedy(m, "counteract_side_effect"), goal)
    assert [(c.nodes, c.polarity.value) for c in counter.cycles_added] == [
        (("fix", "side_effect_counter", "side_effect", "problem"), "balancing")]


def test_shifting_the_burden():
    g = _graph(("symptom", "quick_fix", 1), ("quick_fix", "symptom", -1), ("symptom", "fundamental", 1),
               ("fundamental", "symptom", -1), ("quick_fix", "side_effect", 1), ("side_effect", "fundamental", -1))
    [m] = [m for m in find_patterns(g) if m.pattern_id == "shifting_the_burden"]
    report = evaluate_edits(g, compile_remedy(m, "protect_capability"), {("quick_fix", "symptom"): NetEffect.NEGATIVE})
    assert (report.goals[0].before, report.goals[0].after) == (NetEffect.MIXED, NetEffect.NEGATIVE)


def test_limits_to_growth():
    g = _graph(("action", "performance", 1), ("performance", "action", 1),
               ("performance", "slowing", 1), ("slowing", "performance", -1))
    [m] = [m for m in find_patterns(g) if m.pattern_id == "limits_to_growth"]
    relieve = evaluate_edits(g, compile_remedy(m, "relieve_limit"), {})
    assert [(c.nodes, c.polarity.value) for c in relieve.cycles_removed] == [(("performance", "slowing"), "balancing")]
    build = evaluate_edits(g, compile_remedy(m, "build_capacity"), {})
    assert [(c.nodes, c.polarity.value) for c in build.cycles_added] == [
        (("performance", "slowing_capacity", "slowing"), "reinforcing")]
