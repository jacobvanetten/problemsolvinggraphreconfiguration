import pytest

from signedgraph import (
    NetEffect,
    Polarity,
    cycles,
    delay_report,
    effect_timeline,
    net_effect,
    path_signs,
    seeded_toy_graph,
    toy_graph,
)

NEW_NODES = {
    "improved_seed", "seed_adoption", "adopter_yield", "adopter_quality",
    "adopter_price", "adopter_income", "premium_supply", "premium_price",
    "breeder_income", "breeders_rights", "breeding_investment", "consumer_welfare",
}


@pytest.fixture
def g():
    return seeded_toy_graph()


def _steps(graph, a, b):
    return [(s.time, s.effect, s.n_paths) for s in effect_timeline(graph, a, b)]


def test_seed_extends_baseline():
    base, seeded = toy_graph(), seeded_toy_graph()
    assert set(base.edges) < set(seeded.edges)
    assert {n.id for n in seeded.nodes} - {n.id for n in base.nodes} == NEW_NODES
    assert seeded.time_unit == "season"
    assert all(e.worth is not None for e in seeded.edges)


def test_breeder_adds_reinforcing_innovation_loops(g):
    base = [c.nodes for c in cycles(toy_graph())]
    new = [(c.nodes, c.polarity, c.delay) for c in cycles(g) if c.nodes not in base]
    assert new == [
        (("breeder_income", "breeding_investment", "improved_seed"), Polarity.REINFORCING, 6),
        (("breeder_income", "breeding_investment", "improved_seed", "seed_adoption"), Polarity.REINFORCING, 7),
    ]


def test_seed_leaves_baseline_effects_unchanged(g):
    base = toy_graph()
    ids = [n.id for n in base.nodes]
    for a in ids:
        for b in ids:
            if a != b:
                assert net_effect(path_signs(g, a, b)) is net_effect(path_signs(base, a, b))


def test_adopter_income_paths(g):
    assert [(p.nodes, p.sign, p.delay) for p in path_signs(g, "improved_seed", "adopter_income")] == [
        (("improved_seed", "adopter_yield", "adopter_income"), 1, 1),
        (("improved_seed", "adopter_quality", "adopter_price", "adopter_income"), 1, 1),
        (("improved_seed", "seed_adoption", "crop_yield", "food_price", "adopter_price", "adopter_income"), -1, 2),
        (("improved_seed", "seed_adoption", "premium_supply", "premium_price", "adopter_price", "adopter_income"), -1, 2),
    ]


def test_adopters_gain_first_then_gains_erode(g):
    assert _steps(g, "improved_seed", "adopter_income") == [
        (1, NetEffect.POSITIVE, 2),
        (2, NetEffect.MIXED, 4),
    ]
    assert _steps(g, "improved_seed", "adopter_price") == [
        (1, NetEffect.POSITIVE, 1),
        (2, NetEffect.MIXED, 3),
    ]


@pytest.mark.parametrize(
    "target, expected",
    [
        ("hunger", [(2, NetEffect.NEGATIVE, 1)]),
        ("farm_income", [(2, NetEffect.NEGATIVE, 1)]),
        ("food_price", [(2, NetEffect.NEGATIVE, 1)]),
        ("crop_yield", [(2, NetEffect.POSITIVE, 1)]),
        ("premium_price", [(2, NetEffect.NEGATIVE, 1)]),
        ("consumer_welfare", [(2, NetEffect.POSITIVE, 3)]),
        ("breeder_income", [(1, NetEffect.POSITIVE, 1), (2, NetEffect.POSITIVE, 2)]),
        ("rainfall", []),
    ],
)
def test_spread_effects_arrive_with_adoption(g, target, expected):
    assert _steps(g, "improved_seed", target) == expected


def test_breeders_rights_lengthen_window_and_postpone_hunger_relief(g):
    report = delay_report(g, "improved_seed", "seed_adoption", 4)
    changes = {(c.source, c.target): c for c in report.timeline_changes}
    income = changes[("improved_seed", "adopter_income")]
    assert [(s.time, s.effect) for s in income.after] == [(1, NetEffect.POSITIVE), (6, NetEffect.MIXED)]
    hunger = changes[("improved_seed", "hunger")]
    assert [(s.time, s.effect) for s in hunger.after] == [(6, NetEffect.NEGATIVE)]
    consumers = changes[("improved_seed", "consumer_welfare")]
    assert [(s.time, s.effect) for s in consumers.after] == [(6, NetEffect.POSITIVE)]
    # The innovation loop through seed_adoption gets longer.
    assert [(c.before, c.after) for c in report.cycle_changes] == [(7, 11)]
    # Rights' long-run benefit to consumers (via reinvested royalties) also comes later.
    rights = changes[("breeders_rights", "consumer_welfare")]
    assert [(s.time, s.effect) for s in rights.after] == [(0, NetEffect.NEGATIVE), (11, NetEffect.MIXED)]


@pytest.mark.parametrize(
    "target, expected",
    [
        ("breeder_income", [(0, NetEffect.MIXED, 2)]),  # royalty per bag +, fewer growers -
        ("consumer_welfare", [(0, NetEffect.NEGATIVE, 3), (7, NetEffect.MIXED, 6)]),
        ("hunger", [(0, NetEffect.POSITIVE, 1), (7, NetEffect.MIXED, 2)]),
        ("adopter_income", [(0, NetEffect.POSITIVE, 2), (6, NetEffect.MIXED, 6), (7, NetEffect.MIXED, 8)]),
    ],
)
def test_who_gains_from_breeders_rights(g, target, expected):
    assert _steps(g, "breeders_rights", target) == expected
