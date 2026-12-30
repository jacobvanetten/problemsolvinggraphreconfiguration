import pytest
from pydantic import ValidationError

from signedgraph import NetEffect, Node, SignedEdge, SignedGraph, toy_graph
from signedgraph.edits import apply_edits, evaluate_edits


def _g():
    return SignedGraph(
        nodes=(Node(id="a"), Node(id="b"), Node(id="c")),
        edges=(SignedEdge(source="a", target="b", sign=1, passage="a b", delay=1),
               SignedEdge(source="b", target="c", sign=-1, passage="b c")),
        time_unit="season",
        strength_scale=2.0,
    )


def test_each_edit_op():
    g = _g()
    out = apply_edits(g, [
        {"op": "add_node", "node": {"id": "d", "kind": "price"}},
        {"op": "add_edge", "edge": {"source": "c", "target": "d", "sign": 1, "passage": "c d"}},
        {"op": "flip_edge", "source": "b", "target": "c"},
        {"op": "delay_edge", "source": "a", "target": "b", "extra": 2},
        {"op": "update_edge", "source": "c", "target": "d", "fields": {"worth": 2.0}},
    ])
    assert out.edge("b", "c").sign == 1
    assert out.edge("a", "b").delay == 3
    assert out.edge("c", "d").worth == 2.0
    assert (out.time_unit, out.strength_scale) == ("season", 2.0)
    gone = apply_edits(out, [{"op": "remove_node", "id": "b"}])
    assert {n.id for n in gone.nodes} == {"a", "c", "d"}
    assert [e.key for e in gone.edges] == [("c", "d")]
    assert apply_edits(g, [{"op": "remove_edge", "source": "a", "target": "b"}]).edges == (g.edge("b", "c"),)
    assert g.edge("b", "c").sign == -1  # original untouched


def test_edit_errors():
    g = _g()
    with pytest.raises(KeyError):
        apply_edits(g, [{"op": "remove_edge", "source": "c", "target": "a"}])
    with pytest.raises(KeyError):
        apply_edits(g, [{"op": "remove_node", "id": "z"}])
    with pytest.raises(ValueError, match="unknown edit op"):
        apply_edits(g, [{"op": "teleport"}])
    with pytest.raises(ValidationError):  # duplicate edge
        apply_edits(g, [{"op": "add_edge", "edge": {"source": "a", "target": "b", "sign": -1, "passage": "x"}}])
    with pytest.raises(ValidationError):  # negative delay
        apply_edits(g, [{"op": "delay_edge", "source": "b", "target": "c", "extra": -1}])


def test_evaluate_edits_goals_and_loops():
    g = toy_graph()
    report = evaluate_edits(
        g,
        [{"op": "flip_edge", "source": "food_price", "target": "hunger"}],
        {("rainfall", "hunger"): NetEffect.POSITIVE, ("food_price", "hunger"): NetEffect.POSITIVE},
    )
    [rain, price] = report.goals
    assert (rain.before, rain.after, rain.met_before, rain.met_after) == (NetEffect.MIXED, NetEffect.POSITIVE, False, True)
    assert (price.before, price.after, price.met_after) == (NetEffect.POSITIVE, NetEffect.NEGATIVE, False)
    assert not report.all_met
    # The reinforcing hunger/labour loop becomes balancing: removed and added.
    assert [(c.nodes, c.polarity.value) for c in report.cycles_removed] == [
        (("crop_yield", "food_price", "hunger", "labour_productivity"), "reinforcing")]
    assert [c.polarity.value for c in report.cycles_added] == ["balancing"]
    text = report.summary()
    assert "flip food_price -> hunger" in text and "mixed => positive (met)" in text


def test_goal_with_no_path():
    report = evaluate_edits(toy_graph(), [], {("hunger", "rainfall"): NetEffect.NONE})
    assert report.goals[0].met_after and report.edits == ()
