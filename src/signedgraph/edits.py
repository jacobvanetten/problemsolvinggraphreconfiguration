"""Generic graph edits and a report of what they change against stated goals.

Edits are plain dicts, as in ``lab.toolkit.edits``, so that named remedies (see
``signedgraph.patterns``) compile to edit lists and a remedy and its hand-written edits
give the same report by construction:

    {"op": "add_node", "node": {...Node fields...}}
    {"op": "remove_node", "id": node_id}                  # also removes its edges
    {"op": "add_edge", "edge": {...SignedEdge fields...}}
    {"op": "remove_edge", "source": u, "target": v}
    {"op": "update_edge", "source": u, "target": v, "fields": {...}}
    {"op": "flip_edge", "source": u, "target": v}
    {"op": "delay_edge", "source": u, "target": v, "extra": k}

Edits apply in order to copies; the graph is revalidated after every edit.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from pydantic import BaseModel, ConfigDict

from signedgraph.analysis import Cycle, EffectStep, NetEffect, cycles, effect_timeline, format_timeline
from signedgraph.schema import Node, SignedEdge, SignedGraph

Edit = dict[str, Any]


def _apply_one(graph: SignedGraph, ed: Edit) -> SignedGraph:
    op = ed["op"]
    nodes, edges = list(graph.nodes), list(graph.edges)
    if op == "add_node":
        nodes.append(Node.model_validate(ed["node"]))
    elif op == "remove_node":
        nid = ed["id"]
        if nid not in {n.id for n in nodes}:
            raise KeyError(f"unknown node {nid!r}")
        nodes = [n for n in nodes if n.id != nid]
        edges = [e for e in edges if nid not in e.key]
    elif op == "add_edge":
        edges.append(SignedEdge.model_validate(ed["edge"]))
    elif op in ("remove_edge", "update_edge", "flip_edge", "delay_edge"):
        key = (ed["source"], ed["target"])
        old = graph.edge(*key)
        if op == "remove_edge":
            edges = [e for e in edges if e.key != key]
        else:
            new = {
                "update_edge": lambda: old.updated(**ed["fields"]),
                "flip_edge": old.flipped,
                "delay_edge": lambda: old.updated(delay=old.delay + ed["extra"]),
            }[op]()
            edges = [new if e.key == key else e for e in edges]
    else:
        raise ValueError(f"unknown edit op {op!r}")
    return SignedGraph(nodes=tuple(nodes), edges=tuple(edges), time_unit=graph.time_unit,
                       strength_scale=graph.strength_scale)


def apply_edits(graph: SignedGraph, edits: Iterable[Edit]) -> SignedGraph:
    out = graph
    for ed in edits:
        out = _apply_one(out, ed)
    return out


class GoalCheck(BaseModel):
    """Whether the net effect of ``source`` on ``target`` is the ``wanted`` one, before and after."""

    model_config = ConfigDict(frozen=True)

    source: str
    target: str
    wanted: NetEffect
    before: NetEffect
    after: NetEffect
    before_timeline: tuple[EffectStep, ...]
    after_timeline: tuple[EffectStep, ...]

    @property
    def met_before(self) -> bool:
        return self.before is self.wanted

    @property
    def met_after(self) -> bool:
        return self.after is self.wanted


class EditReport(BaseModel):
    """Goals before and after a list of edits, plus the cycles they create or remove.

    A cycle whose sign changes counts as removed and added. Goals use steady-state net
    effects; the timelines show when they hold.
    """

    model_config = ConfigDict(frozen=True)

    edits: tuple[Edit, ...]
    goals: tuple[GoalCheck, ...]
    cycles_added: tuple[Cycle, ...]
    cycles_removed: tuple[Cycle, ...]

    @property
    def all_met(self) -> bool:
        return all(g.met_after for g in self.goals)

    def summary(self) -> str:
        lines = [f"{len(self.edits)} edit(s): " + "; ".join(_describe(e) for e in self.edits)]
        for g in self.goals:
            mark = "met" if g.met_after else "not met"
            lines.append(f"  goal {g.source} on {g.target} = {g.wanted}: {g.before} => {g.after} ({mark})")
            if g.before_timeline != g.after_timeline:
                lines.append(f"    timeline: {format_timeline(g.before_timeline)} => {format_timeline(g.after_timeline)}")
        for c in self.cycles_added:
            lines.append(f"  new {c.polarity} loop: {' -> '.join(c.nodes)}")
        for c in self.cycles_removed:
            lines.append(f"  removed {c.polarity} loop: {' -> '.join(c.nodes)}")
        return "\n".join(lines)


def _describe(ed: Edit) -> str:
    op = ed["op"]
    if op == "add_node":
        return f"add node {ed['node']['id']}"
    if op == "remove_node":
        return f"remove node {ed['id']}"
    if op == "add_edge":
        e = ed["edge"]
        return f"add {e['source']} -> {e['target']} ({int(e['sign']):+d})"
    extra = f" by {ed['extra']}" if op == "delay_edge" else ""
    return f"{op.replace('_edge', '')} {ed['source']} -> {ed['target']}{extra}"


def evaluate_edits(
    graph: SignedGraph, edits: Iterable[Edit], goals: Mapping[tuple[str, str], NetEffect]
) -> EditReport:
    """Apply ``edits`` and check each goal ``(source, target) -> wanted net effect``."""
    edits = tuple(edits)
    after = apply_edits(graph, edits)
    checks = []
    for (a, b), wanted in goals.items():
        tb, ta = effect_timeline(graph, a, b), effect_timeline(after, a, b)
        checks.append(
            GoalCheck(
                source=a,
                target=b,
                wanted=wanted,
                before=tb[-1].effect if tb else NetEffect.NONE,
                after=ta[-1].effect if ta else NetEffect.NONE,
                before_timeline=tuple(tb),
                after_timeline=tuple(ta),
            )
        )
    cb = {(c.nodes, c.sign): c for c in cycles(graph)}
    ca = {(c.nodes, c.sign): c for c in cycles(after)}
    return EditReport(
        edits=edits,
        goals=tuple(checks),
        cycles_added=tuple(ca[k] for k in ca if k not in cb),
        cycles_removed=tuple(cb[k] for k in cb if k not in ca),
    )
