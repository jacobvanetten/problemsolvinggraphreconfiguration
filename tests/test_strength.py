import math

import numpy as np
import pandas as pd
import pytest

from signedgraph import (
    Node,
    SignedEdge,
    SignedGraph,
    net_effect_probability,
    probabilities_dataframe,
    probability_timeline,
    seeded_toy_graph,
    worths_from_tricot,
)
from signedgraph.strength import sample_log_strengths


def _graph(*edges, nodes="abxy"):
    return SignedGraph(
        nodes=tuple(Node(id=n) for n in nodes),
        edges=tuple(
            SignedEdge(source=s, target=t, sign=sg, worth=w, delay=d, passage=f"{s} {t}")
            for s, t, sg, w, d in edges
        ),
    )


def _rivals(w_pos=1.0, w_neg=1.0):
    # a -> x -> b is positive, a -> y -> b is negative; worths on the first edges.
    return _graph(("a", "x", 1, w_pos, 0), ("x", "b", 1, 1.0, 0), ("a", "y", 1, w_neg, 0), ("y", "b", -1, 1.0, 0))


def test_sampler_matches_plackett_luce_definition():
    g = _graph(("a", "b", 1, 3.0, 0), ("x", "y", 1, 1.0, 0))
    s = sample_log_strengths(g, [("a", "b"), ("x", "y")], 200_000, np.random.default_rng(1))
    assert (s[:, 0] > s[:, 1]).mean() == pytest.approx(3 / 4, abs=0.005)


def test_median_strength_equals_worth():
    g = _graph(("a", "b", 1, 2.5, 0))
    s = sample_log_strengths(g, [("a", "b")], 200_000, np.random.default_rng(2))
    assert math.exp(np.median(s)) == pytest.approx(2.5, rel=0.02)


def test_estimation_error_adds_spread():
    g = _graph(("a", "b", 1, 1.0, 0)).with_edge_changes("a", "b", log_worth_se=1.0)
    rng = np.random.default_rng(3)
    with_err = sample_log_strengths(g, [("a", "b")], 100_000, rng)
    without = sample_log_strengths(g, [("a", "b")], 100_000, rng, estimation_error=False)
    # Gumbel variance pi^2/6; adding N(0, 1) gives pi^2/6 + 1.
    assert without.var() == pytest.approx(math.pi**2 / 6, rel=0.03)
    assert with_err.var() == pytest.approx(math.pi**2 / 6 + 1, rel=0.03)


def test_symmetric_rivals_are_a_coin_flip():
    r = net_effect_probability(_rivals(), "a", "b", n_samples=100_000)
    assert r.p_positive_total == pytest.approx(0.5, abs=0.01)
    assert r.p_positive_strongest == pytest.approx(0.5, abs=0.01)


def test_stronger_positive_path_raises_probability():
    weak = net_effect_probability(_rivals(1.0), "a", "b").p_positive_total
    strong = net_effect_probability(_rivals(4.0), "a", "b").p_positive_total
    assert 0.5 < weak + 0.05 and strong > weak + 0.2


def test_single_sign_is_certain_and_no_path_is_none():
    g = _rivals()
    assert net_effect_probability(g, "a", "x").p_positive_total == 1.0
    assert net_effect_probability(g, "y", "b").p_positive_total == 0.0
    none = net_effect_probability(g, "b", "a")
    assert (none.n_paths, none.p_positive_total, none.median_total) == (0, None, None)


def test_reproducible_with_seed():
    g = _rivals(2.0)
    assert net_effect_probability(g, "a", "b", seed=7) == net_effect_probability(g, "a", "b", seed=7)
    assert net_effect_probability(g, "a", "b", seed=7) != net_effect_probability(g, "a", "b", seed=8)


def test_missing_worth_is_an_error():
    g = _rivals().with_edge_changes("y", "b", worth=None)
    with pytest.raises(ValueError, match="y->b"):
        net_effect_probability(g, "a", "b")


def test_time_filter_and_timeline():
    g = _graph(("a", "x", 1, 1.0, 1), ("x", "b", 1, 1.0, 0), ("a", "y", 1, 1.0, 3), ("y", "b", -1, 1.0, 0))
    assert net_effect_probability(g, "a", "b", time=0).n_paths == 0
    early = net_effect_probability(g, "a", "b", time=2)
    assert (early.n_paths, early.p_positive_total) == (1, 1.0)
    steps = probability_timeline(g, "a", "b")
    assert [(s.time, s.n_paths) for s in steps] == [(1, 1), (3, 2)]
    df = probabilities_dataframe(steps)
    assert list(df["time"]) == [1, 3]


def _tricot_df():
    return pd.DataFrame(
        {
            "criterion": ["strength"] * 3,
            "unit_id": ["a->x", "anchor", "a->y"],
            "log_worth": [0.5, -0.2, -0.3],
            "worth": [0.5, 0.25, 0.25],
            "se": [0.2, 0.2, 0.2],
            "quasi_se": [0.2, math.sqrt(0.05), 0.2],
            "quasi_var": [0.04, 0.05, 0.04],
            "n_blocks": [4, 4, 4],
        }
    )


def test_worths_from_tricot_rescales_to_anchor():
    g = worths_from_tricot(_rivals(), _tricot_df(), anchor="anchor")
    assert g.edge("a", "x").worth == pytest.approx(math.exp(0.7))
    assert g.edge("a", "x").log_worth_se == pytest.approx(0.3)
    assert g.edge("a", "y").worth == pytest.approx(math.exp(-0.1))
    assert g.edge("x", "b").worth == 1.0  # no unit: unchanged


def test_worths_from_tricot_unit_ids_and_errors():
    df = _tricot_df()
    g = worths_from_tricot(_rivals(), df, "anchor", unit_ids={"a->x": ("x", "b"), "a->y": ("y", "b")})
    assert g.edge("x", "b").worth == pytest.approx(math.exp(0.7))
    with pytest.raises(ValueError, match="anchor"):
        worths_from_tricot(_rivals(), df, anchor="nope")
    with pytest.raises(ValueError, match="match no edge"):
        worths_from_tricot(_rivals(), df.assign(unit_id=["a->x", "anchor", "q->r"]), "anchor")
    two = pd.concat([df, df.assign(criterion="other")])
    with pytest.raises(ValueError, match="criterion"):
        worths_from_tricot(_rivals(), two, "anchor")
    assert worths_from_tricot(_rivals(), two, "anchor", criterion="other").edge("a", "x").worth > 1


def test_seeded_scenario_probabilities():
    g = seeded_toy_graph()
    early = net_effect_probability(g, "improved_seed", "adopter_income", time=1)
    assert (early.n_paths, early.p_positive_total) == (2, 1.0)
    later = net_effect_probability(g, "improved_seed", "adopter_income")
    assert later.n_paths == 4 and 0.0 < later.p_positive_total < 1.0
    protected = g.with_delayed_edge("improved_seed", "seed_adoption", 4)
    assert net_effect_probability(protected, "improved_seed", "adopter_income", time=5).p_positive_total == 1.0
    assert net_effect_probability(g, "improved_seed", "hunger").p_positive_total == 0.0
    # Rights hurt consumers for sure until reinvested royalties pay off (t=7).
    assert net_effect_probability(g, "breeders_rights", "consumer_welfare", time=6).p_positive_total == 0.0
    assert 0.0 < net_effect_probability(g, "breeders_rights", "consumer_welfare").p_positive_total < 1.0
