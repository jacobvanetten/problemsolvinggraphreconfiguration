import pytest

from signedgraph import (
    NetEffect,
    Node,
    SignedEdge,
    SignedGraph,
    arrived,
    cycles,
    cycles_dataframe,
    delay_report,
    effect_at,
    effect_timeline,
    net_effect,
    path_signs,
    toy_graph,
)


def _graph(*edges, nodes="abc"):
    return SignedGraph(
        nodes=tuple(Node(id=n) for n in nodes),
        edges=tuple(SignedEdge(source=s, target=t, sign=sg, delay=d, passage=f"{s} {t}") for s, t, sg, d in edges),
        time_unit="season",
    )


@pytest.fixture
def race():
    # a -> b directly (+, 1 season) and via c (+ then -, 0 + 3 seasons).
    return _graph(("a", "b", 1, 1), ("a", "c", 1, 0), ("c", "b", -1, 3))


def test_path_delay_is_sum_of_edge_delays(race):
    paths = path_signs(race, "a", "b")
    assert [(p.nodes, p.sign, p.delay) for p in paths] == [
        (("a", "b"), 1, 1),
        (("a", "c", "b"), -1, 3),
    ]
    assert [p.nodes for p in arrived(paths, 2)] == [("a", "b")]


def test_effect_timeline(race):
    steps = effect_timeline(race, "a", "b")
    assert [(s.time, s.effect, s.n_paths) for s in steps] == [
        (1, NetEffect.POSITIVE, 1),
        (3, NetEffect.MIXED, 2),
    ]
    assert effect_at(race, "a", "b", 0) is NetEffect.NONE
    assert effect_at(race, "a", "b", 2) is NetEffect.POSITIVE
    assert effect_at(race, "a", "b", 99) is NetEffect.MIXED
    assert effect_timeline(race, "b", "a") == []


def test_zero_delays_give_one_step_equal_to_net_effect():
    g = toy_graph()
    steps = effect_timeline(g, "rainfall", "hunger")
    assert [(s.time, s.effect) for s in steps] == [(0, net_effect(path_signs(g, "rainfall", "hunger")))]


def test_cycle_delay():
    g = _graph(("a", "b", 1, 1), ("b", "a", -1, 2), nodes="ab")
    [c] = cycles(g)
    assert (c.nodes, c.delay) == (("a", "b"), 3)
    assert list(cycles_dataframe(g)["delay"]) == [3]


def test_delay_report_moves_arrival(race):
    report = delay_report(race, "a", "b", 5)
    assert (report.old_delay, report.new_delay) == (1, 6)
    [change] = report.timeline_changes
    assert (change.source, change.target) == ("a", "b")
    assert [(s.time, s.effect) for s in change.after] == [
        (3, NetEffect.NEGATIVE),
        (6, NetEffect.MIXED),
    ]
    assert "before: positive from t=1 (1 path), mixed from t=3 (2 paths)" in report.summary()


def test_delay_report_cycle_changes():
    g = _graph(("a", "b", 1, 1), ("b", "a", -1, 2), nodes="ab")
    report = delay_report(g, "a", "b", 2)
    assert [(c.nodes, c.before, c.after) for c in report.cycle_changes] == [(("a", "b"), 3, 5)]


def test_delay_report_missing_edge_raises(race):
    with pytest.raises(KeyError):
        delay_report(race, "b", "a", 1)
