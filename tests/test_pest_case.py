"""pest_toy_graph(): every system archetype matches; remedies tested against goals."""

import pytest

from signedgraph import NetEffect, cycles, effect_timeline, pest_toy_graph
from signedgraph.edits import evaluate_edits
from signedgraph.patterns import compile_remedy, find_patterns

GOALS = {
    ("spraying", "pest_damage"): NetEffect.NEGATIVE,
    ("spraying", "crop_yield"): NetEffect.POSITIVE,
}


@pytest.fixture
def g():
    return pest_toy_graph()


def _one(g, pattern_id, **roles):
    [m] = [m for m in find_patterns(g) if m.pattern_id == pattern_id
           and all(m.roles[k] == v for k, v in roles.items())]
    return m


def _steps(timeline):
    return [(s.time, s.effect, s.n_paths) for s in timeline]


def test_structure(g):
    assert (len(g.nodes), len(g.edges)) == (8, 13)
    assert [(c.nodes, c.polarity.value, c.delay) for c in cycles(g)] == [
        (("crop_yield", "fertiliser_use"), "reinforcing", 0),
        (("crop_yield", "nutrient_mining"), "balancing", 2),
        (("ipm_adoption", "pest_damage"), "balancing", 2),
        (("pest_damage", "spraying"), "balancing", 0),
        (("pest_damage", "spraying", "pest_resistance"), "reinforcing", 3),
        (("enemy_mortality", "ipm_adoption", "pest_damage", "spraying"), "reinforcing", 2),
    ]
    # The fix works at once, then fails: lost natural enemies (t=2), resistance (t=3).
    assert _steps(effect_timeline(g, "spraying", "pest_damage")) == [
        (0, NetEffect.NEGATIVE, 1), (2, NetEffect.MIXED, 2), (3, NetEffect.MIXED, 3)]


def test_each_archetype_matches_once_on_direct_links(g):
    assert [(m.pattern_id, m.roles) for m in find_patterns(g)] == [
        ("fixes_that_fail", {"problem": "pest_damage", "fix": "spraying", "side_effect": "pest_resistance"}),
        ("limits_to_growth", {"action": "fertiliser_use", "performance": "crop_yield", "slowing": "nutrient_mining"}),
        ("shifting_the_burden", {"symptom": "pest_damage", "quick_fix": "spraying",
                                 "fundamental": "ipm_adoption", "side_effect": "enemy_mortality"}),
    ]


def test_two_step_paths_add_three_readings(g):
    # Checked by hand: enemy loss as a delayed side effect (via IPM), and the spraying-
    # resistance escalation as growth held back by IPM, read from either end.
    assert [(m.pattern_id, tuple(m.roles.values()), {k: p for k, p in m.links.items() if len(p) > 2})
            for m in find_patterns(g, max_length=2)] == [
        ("fixes_that_fail", ("pest_damage", "spraying", "enemy_mortality"),
         {"side_effect->problem": ("enemy_mortality", "ipm_adoption", "pest_damage")}),
        ("fixes_that_fail", ("pest_damage", "spraying", "pest_resistance"), {}),
        ("limits_to_growth", ("fertiliser_use", "crop_yield", "nutrient_mining"), {}),
        ("limits_to_growth", ("pest_resistance", "pest_damage", "ipm_adoption"),
         {"performance->action": ("pest_damage", "spraying", "pest_resistance")}),
        ("limits_to_growth", ("spraying", "pest_damage", "ipm_adoption"),
         {"action->performance": ("spraying", "pest_resistance", "pest_damage")}),
        ("shifting_the_burden", ("pest_damage", "spraying", "ipm_adoption", "enemy_mortality"), {}),
    ]


def test_one_archetype_remedy_is_not_enough(g):
    edits = compile_remedy(_one(g, "fixes_that_fail"), "mitigate_side_effect")
    assert edits == [{"op": "remove_edge", "source": "spraying", "target": "pest_resistance"}]
    report = evaluate_edits(g, edits, GOALS)
    pests, yields = report.goals
    assert _steps(pests.after_timeline) == [(0, NetEffect.NEGATIVE, 1), (2, NetEffect.MIXED, 2)]
    assert not pests.met_after and not yields.met_after
    assert [c.nodes for c in report.cycles_removed] == [("pest_damage", "spraying", "pest_resistance")]


def test_remedies_for_both_overlapping_archetypes_meet_the_goals(g):
    edits = (compile_remedy(_one(g, "fixes_that_fail"), "mitigate_side_effect")
             + compile_remedy(_one(g, "shifting_the_burden"), "protect_capability"))
    assert edits[1] == {"op": "remove_edge", "source": "enemy_mortality", "target": "ipm_adoption"}
    report = evaluate_edits(g, edits, GOALS)
    assert report.all_met
    assert [(g.before, g.after) for g in report.goals] == [
        (NetEffect.MIXED, NetEffect.NEGATIVE), (NetEffect.MIXED, NetEffect.POSITIVE)]
    assert [(c.nodes, c.polarity.value) for c in report.cycles_removed] == [
        (("pest_damage", "spraying", "pest_resistance"), "reinforcing"),
        (("enemy_mortality", "ipm_adoption", "pest_damage", "spraying"), "reinforcing"),
    ]
    assert report.cycles_added == ()


def test_limits_to_growth_remedies(g):
    m = _one(g, "limits_to_growth")
    relieve = evaluate_edits(g, compile_remedy(m, "relieve_limit"), {})
    assert [c.nodes for c in relieve.cycles_removed] == [("crop_yield", "nutrient_mining")]
    build = evaluate_edits(g, compile_remedy(m, "build_capacity"), {})
    assert [(c.nodes, c.polarity.value) for c in build.cycles_added] == [
        (("crop_yield", "nutrient_mining_capacity", "nutrient_mining"), "reinforcing")]
    assert build.cycles_removed == ()
