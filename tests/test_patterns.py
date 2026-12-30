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
        links = {f"{e.source}->{e.target}": (f"n_{e.source}", f"n_{e.target}") for e in p.motif.edges}
        for r in p.remedies:
            assert all(ed["link"] in links for ed in r.edits if "link" in ed), (p.id, r.id)
            dummy = Match(pattern_id=p.id, roles={role: f"n_{role}" for role in p.motif.roles}, links=links)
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


# --- motif links matching paths -----------------------------------------------------


def _roles_and_links(matches):
    return [(tuple(m.roles.values()), tuple(m.links.values())) for m in matches]


def test_treadmill_paths_in_seeded_graph(g):
    # Hand-enumerated: supply -> price (-) and price -> producer return (+), each <= 2 edges.
    found = _roles_and_links(m for m in find_patterns(g, max_length=2) if m.pattern_id == "treadmill")
    assert found == [
        (("crop_yield", "adopter_price", "adopter_income"),
         (("crop_yield", "food_price", "adopter_price"), ("adopter_price", "adopter_income"))),
        (("crop_yield", "food_price", "adopter_income"),
         (("crop_yield", "food_price"), ("food_price", "adopter_price", "adopter_income"))),
        (("crop_yield", "food_price", "adopter_price"),
         (("crop_yield", "food_price"), ("food_price", "adopter_price"))),
        (("crop_yield", "food_price", "farm_income"),
         (("crop_yield", "food_price"), ("food_price", "farm_income"))),
        (("premium_supply", "adopter_price", "adopter_income"),
         (("premium_supply", "premium_price", "adopter_price"), ("adopter_price", "adopter_income"))),
        (("premium_supply", "premium_price", "adopter_income"),
         (("premium_supply", "premium_price"), ("premium_price", "adopter_price", "adopter_income"))),
        (("premium_supply", "premium_price", "adopter_price"),
         (("premium_supply", "premium_price"), ("premium_price", "adopter_price"))),
    ]
    assert len(find_patterns(toy_graph(), max_length=2)) == 1
    assert find_patterns(g, max_length=1) == find_patterns(g)


def test_fixes_that_fail_through_an_intermediate():
    # The side effect reaches the problem through health_cost, or the fix reaches it through pollution.
    g = _graph(("problem", "fix", 1), ("fix", "problem", -1), ("fix", "pollution", 1),
               ("pollution", "health_cost", 1), ("health_cost", "problem", 1))
    assert [m for m in find_patterns(g) if m.pattern_id == "fixes_that_fail"] == []
    found = [m for m in find_patterns(g, max_length=2) if m.pattern_id == "fixes_that_fail"]
    assert [(m.roles["side_effect"], m.links["fix->side_effect"], m.links["side_effect->problem"]) for m in found] == [
        ("health_cost", ("fix", "pollution", "health_cost"), ("health_cost", "problem")),
        ("pollution", ("fix", "pollution"), ("pollution", "health_cost", "problem")),
    ]
    assert "fix->side_effect via fix > pollution > health_cost" in found[0].describe()
    # Mitigation cuts the first edge of the fix -> side effect link in both readings.
    for m in found:
        assert compile_remedy(m, "mitigate_side_effect") == [{"op": "remove_edge", "source": "fix", "target": "pollution"}]
    report = evaluate_edits(g, compile_remedy(found[0], "mitigate_side_effect"), {("fix", "problem"): NetEffect.NEGATIVE})
    assert (report.goals[0].before, report.goals[0].after) == (NetEffect.MIXED, NetEffect.NEGATIVE)


def test_path_sign_is_the_product():
    # slowing -> performance must be negative: + then - qualifies, + then + does not.
    base = [("action", "performance", 1), ("performance", "action", 1), ("performance", "slowing", 1)]
    good = _graph(*base, ("slowing", "cost", 1), ("cost", "performance", -1))
    bad = _graph(*base, ("slowing", "cost", 1), ("cost", "performance", 1))
    hits = [m for m in find_patterns(good, max_length=2) if m.pattern_id == "limits_to_growth"]
    # Two readings: the slowing action is cost itself (reached via slowing), or slowing (via cost).
    assert [(m.roles["slowing"], m.links["slowing->performance"]) for m in hits] == [
        ("cost", ("cost", "performance")),
        ("slowing", ("slowing", "cost", "performance")),
    ]
    assert [m for m in find_patterns(bad, max_length=2) if m.pattern_id == "limits_to_growth"] == []
    # Relieving the limit cuts the last edge, next to performance, in both readings.
    for m in hits:
        assert compile_remedy(m, "relieve_limit") == [{"op": "remove_edge", "source": "cost", "target": "performance"}]


def test_link_paths_are_internally_disjoint_and_avoid_roles():
    # With problem = "problem", fix -> problem (-) and side -> problem (+) could only both run
    # through hub, so that reading is rejected. The one match left takes hub as the problem.
    g = _graph(("problem", "fix", 1), ("fix", "hub", -1), ("hub", "problem", 1),
               ("fix", "side", 1), ("side", "hub", 1))
    found = [m for m in find_patterns(g, max_length=2) if m.pattern_id == "fixes_that_fail"]
    assert [m.roles for m in found] == [{"problem": "hub", "fix": "fix", "side_effect": "side"}]
    assert found[0].links["problem->fix"] == ("hub", "problem", "fix")


def test_link_edge_choice_and_errors(g):
    [m] = [m for m in find_patterns(g, max_length=2)
           if m.roles == {"supply": "crop_yield", "price": "adopter_price", "producer_return": "adopter_income"}]
    assert compile_remedy(m, "new_market") == [{"op": "flip_edge", "source": "crop_yield", "target": "food_price"}]
    chosen = compile_remedy(m, "new_market", link_edges={"supply->price": ("food_price", "adopter_price")})
    assert chosen == [{"op": "flip_edge", "source": "food_price", "target": "adopter_price"}]
    with pytest.raises(ValueError, match="not on link"):
        compile_remedy(m, "new_market", link_edges={"supply->price": ("rainfall", "crop_yield")})
    with pytest.raises(ValueError, match="max_length"):
        find_patterns(g, max_length=0)
