"""Pydantic schema for signed directed graphs whose edges cite a source passage.

Besides its sign, an edge may carry a ``delay`` (time steps before the effect arrives)
and a ``worth``: its strength as a Plackett-Luce worth relative to an anchor link of
worth 1 (proportional pass-through, elasticity 1). See ``signedgraph.strength``.
"""

from __future__ import annotations

from typing import Literal

import networkx as nx
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator

Sign = Literal[1, -1]
Origin = Literal["literature", "expert", "hypothesis"]


class Node(BaseModel):
    """A concept in the graph. ``id`` is the stable key; ``label`` is for display.

    ``kind`` is an optional free-form type (e.g. ``"supply"``, ``"price"``, ``"income"``)
    that solution patterns use to match roles; see ``signedgraph.patterns``.
    """

    model_config = ConfigDict(frozen=True)

    id: str = Field(min_length=1)
    label: str | None = None
    kind: str | None = None

    @property
    def display(self) -> str:
        return self.label or self.id


class SignedEdge(BaseModel):
    """A directed causal claim ``source -> target`` with a sign and its evidence.

    ``sign`` is +1 (more source -> more target) or -1 (more source -> less target).
    ``passage`` is the verbatim text the claim was extracted from; it is required,
    because every edge must be traceable to its evidence.
    ``delay`` is the number of time steps (``SignedGraph.time_unit``) before a change in
    ``source`` reaches ``target``. ``worth`` is the edge's Plackett-Luce worth relative
    to the anchor link (worth 1); ``log_worth_se`` is the standard error of its log.
    """

    model_config = ConfigDict(frozen=True)

    source: str = Field(min_length=1)
    target: str = Field(min_length=1)
    sign: Sign
    passage: str = Field(min_length=1)
    citation: str | None = None
    origin: Origin = "hypothesis"
    delay: int = Field(default=0, ge=0)
    worth: float | None = Field(default=None, gt=0)
    log_worth_se: float | None = Field(default=None, ge=0)

    @property
    def key(self) -> tuple[str, str]:
        return (self.source, self.target)

    def updated(self, **changes: object) -> SignedEdge:
        """A validated copy with ``changes`` applied (``model_copy`` skips validation)."""
        return SignedEdge.model_validate(self.model_dump() | changes)

    def flipped(self) -> SignedEdge:
        return self.updated(sign=-self.sign)


class SignedGraph(BaseModel):
    """A signed digraph: at most one edge per ordered node pair, no self-loops.

    ``time_unit`` names the unit of edge delays (e.g. ``"season"``). ``strength_scale``
    is the Gumbel noise scale of edge log-strengths in log-elasticity units: 1 for worths
    taken from one anchor, or the factor fitted from two or more anchors.
    """

    model_config = ConfigDict(frozen=True)

    nodes: tuple[Node, ...] = ()
    edges: tuple[SignedEdge, ...] = ()
    time_unit: str | None = None
    strength_scale: float = Field(default=1.0, gt=0)

    @model_validator(mode="after")
    def _check_integrity(self) -> SignedGraph:
        ids = [n.id for n in self.nodes]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate node ids")
        known = set(ids)
        seen: set[tuple[str, str]] = set()
        for e in self.edges:
            for end in e.key:
                if end not in known:
                    raise ValueError(f"edge {e.source}->{e.target} references unknown node {end!r}")
            if e.source == e.target:
                raise ValueError(f"self-loop on {e.source!r} is not allowed")
            if e.key in seen:
                raise ValueError(f"duplicate edge {e.source}->{e.target}")
            seen.add(e.key)
        return self

    def edge(self, source: str, target: str) -> SignedEdge:
        for e in self.edges:
            if e.key == (source, target):
                return e
        raise KeyError(f"no edge {source}->{target}")

    def with_edge_changes(self, source: str, target: str, **changes: object) -> SignedGraph:
        """Return a new graph with ``changes`` applied (and validated) on ``source -> target``."""
        self.edge(source, target)  # raise KeyError early if absent
        edges = tuple(e.updated(**changes) if e.key == (source, target) else e for e in self.edges)
        return self.model_copy(update={"edges": edges})

    def with_flipped_edge(self, source: str, target: str) -> SignedGraph:
        """Return a new graph with the sign of ``source -> target`` reversed."""
        return self.with_edge_changes(source, target, sign=-self.edge(source, target).sign)

    def with_delayed_edge(self, source: str, target: str, extra: int) -> SignedGraph:
        """Return a new graph with ``extra`` time steps added to the delay of ``source -> target``."""
        return self.with_edge_changes(source, target, delay=self.edge(source, target).delay + extra)

    def to_networkx(self) -> nx.DiGraph:
        """Build a ``nx.DiGraph``. Edge attributes: ``sign``, ``passage``, ``citation``,
        ``origin``, ``delay``, ``worth``, ``log_worth_se``; graph attributes ``time_unit``,
        ``strength_scale``."""
        g = nx.DiGraph(time_unit=self.time_unit, strength_scale=self.strength_scale)
        for n in self.nodes:
            g.add_node(n.id, label=n.label, kind=n.kind)
        for e in self.edges:
            g.add_edge(e.source, e.target, **e.model_dump(exclude={"source", "target"}))
        return g

    @classmethod
    def from_networkx(cls, g: nx.DiGraph) -> SignedGraph:
        nodes = tuple(Node(id=str(n), label=d.get("label"), kind=d.get("kind")) for n, d in g.nodes(data=True))
        edges = tuple(
            SignedEdge(
                source=str(u),
                target=str(v),
                sign=d["sign"],
                passage=d["passage"],
                citation=d.get("citation"),
                origin=d.get("origin", "hypothesis"),
                delay=d.get("delay", 0),
                worth=d.get("worth"),
                log_worth_se=d.get("log_worth_se"),
            )
            for u, v, d in g.edges(data=True)
        )
        return cls(
            nodes=nodes,
            edges=edges,
            time_unit=g.graph.get("time_unit"),
            strength_scale=g.graph.get("strength_scale", 1.0),
        )

    def edges_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame([e.model_dump() for e in self.edges], columns=list(SignedEdge.model_fields))

    @classmethod
    def from_edges_dataframe(
        cls, df: pd.DataFrame, nodes: list[Node] | None = None, time_unit: str | None = None
    ) -> SignedGraph:
        """Build a graph from a dataframe of edges; missing nodes are created from ids.

        Empty cells (NaN) mean "use the field's default".
        """
        records = df.astype(object).where(pd.notna(df), None).to_dict(orient="records")
        edges = tuple(
            SignedEdge.model_validate({k: v for k, v in r.items() if v is not None}) for r in records
        )
        node_list = list(nodes or [])
        known = {n.id for n in node_list}
        for e in edges:
            for end in e.key:
                if end not in known:
                    node_list.append(Node(id=end))
                    known.add(end)
        return cls(nodes=tuple(node_list), edges=edges, time_unit=time_unit)
