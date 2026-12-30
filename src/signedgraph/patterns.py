"""A library of solution patterns: problem motifs with remedies that compile to edits.

A :class:`Pattern` is a small signed motif whose nodes are *roles*, optionally limited to
node kinds (``Node.kind``), plus :class:`Remedy` templates. ``find_patterns`` matches
motifs against a graph (subgraph monomorphism: the graph may have extra edges among the
matched nodes). ``compile_remedy`` turns a remedy into an edit list for one match, and
``signedgraph.edits.evaluate_edits`` checks the result against goals. Remedies compose:
concatenate their edit lists.

Remedy templates use ``{role}`` and ``{param}`` placeholders; a value that is exactly
``"{name}"`` keeps the parameter's type (e.g. an integer delay). Edges a remedy adds are
``origin="hypothesis"``; their passage is the remedy's library text and their citation is
``"pattern library: <pattern>/<remedy>"``. The library descriptions are our own summaries
of the cited sources, not quotations from them.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any, Literal

import networkx as nx
from networkx.algorithms.isomorphism import DiGraphMatcher
from pydantic import BaseModel, ConfigDict, Field

from signedgraph.edits import Edit
from signedgraph.schema import Sign, SignedGraph

RemedyKind = Literal["cut", "flip", "delay", "add_loop", "add_node"]

SENGE_1990 = "Senge, P. M. (1990). The Fifth Discipline: The Art and Practice of the Learning Organization. Doubleday."
KIM_ANDERSON_1998 = "Kim, D. H., & Anderson, V. (1998). Systems Archetype Basics. Pegasus Communications."
COCHRANE_1958 = "Cochrane, W. W. (1958). Farm Prices: Myth and Reality. University of Minnesota Press."


class MotifEdge(BaseModel):
    model_config = ConfigDict(frozen=True)

    source: str
    target: str
    sign: Sign


class Motif(BaseModel):
    """Roles (each with allowed node kinds, or ``None`` for any) and the signed edges between them."""

    model_config = ConfigDict(frozen=True)

    roles: dict[str, tuple[str, ...] | None]
    edges: tuple[MotifEdge, ...]


class Remedy(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    name: str
    kind: RemedyKind
    description: str
    conditions: str
    edits: tuple[dict[str, Any], ...]
    params: tuple[str, ...] = ()
    defaults: dict[str, Any] = Field(default_factory=dict)


class Pattern(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    name: str
    description: str
    sources: tuple[str, ...]
    motif: Motif
    remedies: tuple[Remedy, ...]

    def remedy(self, remedy_id: str) -> Remedy:
        for r in self.remedies:
            if r.id == remedy_id:
                return r
        raise KeyError(f"pattern {self.id!r} has no remedy {remedy_id!r}")


class Match(BaseModel):
    model_config = ConfigDict(frozen=True)

    pattern_id: str
    roles: dict[str, str]

    def describe(self) -> str:
        return f"{self.pattern_id}: " + ", ".join(f"{r}={n}" for r, n in self.roles.items())


def _e(source: str, target: str, sign: int) -> MotifEdge:
    return MotifEdge(source=source, target=target, sign=sign)  # type: ignore[arg-type]


def _add_edge(source: str, target: str, sign: int) -> dict[str, Any]:
    return {"op": "add_edge", "edge": {"source": source, "target": target, "sign": sign,
                                       "passage": "{_passage}", "citation": "{_citation}", "origin": "hypothesis"}}


TREADMILL = Pattern(
    id="treadmill",
    name="Supply treadmill",
    description=(
        "More supply lowers the price, and the price is what producers receive, so producers' "
        "gains from producing more are competed away (the agricultural treadmill)."
    ),
    sources=(COCHRANE_1958,),
    motif=Motif(
        roles={"supply": ("supply",), "price": ("price",), "producer_return": ("income", "price")},
        edges=(_e("supply", "price", -1), _e("price", "producer_return", 1)),
    ),
    remedies=(
        Remedy(
            id="price_floor", name="Contract or price floor", kind="cut",
            description="A contract or price floor decouples what producers receive from the market price.",
            conditions="A buyer, cooperative or the state can guarantee the price and bear its cost.",
            edits=({"op": "remove_edge", "source": "{price}", "target": "{producer_return}"},),
        ),
        Remedy(
            id="new_market", name="New market or differentiation", kind="flip",
            description="Larger volumes open buyers who pay more (processors, export), so more supply raises the price.",
            conditions="Volume or aggregation thresholds give access to better-paying markets.",
            edits=({"op": "flip_edge", "source": "{supply}", "target": "{price}"},),
        ),
        Remedy(
            id="exclusivity", name="Exclusivity (breeders' rights, patents)", kind="delay",
            description="Protection slows the spread of new supply, so the first producers gain for longer.",
            conditions="The innovation can be protected and the protection enforced.",
            edits=({"op": "delay_edge", "source": "{driver}", "target": "{supply}", "extra": "{extra}"},),
            params=("driver", "extra"), defaults={"extra": 4},
        ),
        Remedy(
            id="supply_management", name="Supply management", kind="add_loop",
            description="When the price falls, producers coordinate to expand less, closing a balancing loop.",
            conditions="Producers can coordinate output (cooperative, quotas) and members comply.",
            edits=(_add_edge("{price}", "{driver}", 1),),
            params=("driver",),
        ),
        Remedy(
            id="value_addition", name="Value addition", kind="add_node",
            description="Processing or branding turns extra supply into producer income without going through the price.",
            conditions="Producers can reach processing capacity and a market for the processed product.",
            edits=(
                {"op": "add_node", "node": {"id": "{supply}_processing", "label": "processing of {supply}",
                                            "kind": "processing"}},
                _add_edge("{supply}", "{supply}_processing", 1),
                _add_edge("{supply}_processing", "{producer_return}", 1),
            ),
        ),
    ),
)

FIXES_THAT_FAIL = Pattern(
    id="fixes_that_fail",
    name="Fixes that fail",
    description="A fix relieves the problem, but its side effect feeds the problem back, often after a delay.",
    sources=(SENGE_1990, KIM_ANDERSON_1998),
    motif=Motif(
        roles={"problem": None, "fix": None, "side_effect": None},
        edges=(_e("problem", "fix", 1), _e("fix", "problem", -1),
               _e("fix", "side_effect", 1), _e("side_effect", "problem", 1)),
    ),
    remedies=(
        Remedy(
            id="mitigate_side_effect", name="Mitigate the side effect", kind="cut",
            description="Change how the fix is applied so it no longer produces the side effect.",
            conditions="The side effect comes from how the fix is done, not from the fix itself.",
            edits=({"op": "remove_edge", "source": "{fix}", "target": "{side_effect}"},),
        ),
        Remedy(
            id="counteract_side_effect", name="Counteract the side effect", kind="add_node",
            description="Pair the fix with a measure that reduces its side effect.",
            conditions="A counter-measure exists and is applied whenever the fix is.",
            edits=(
                {"op": "add_node", "node": {"id": "{side_effect}_counter", "label": "counter to {side_effect}"}},
                _add_edge("{fix}", "{side_effect}_counter", 1),
                _add_edge("{side_effect}_counter", "{side_effect}", -1),
            ),
        ),
    ),
)

SHIFTING_THE_BURDEN = Pattern(
    id="shifting_the_burden",
    name="Shifting the burden",
    description=(
        "A quick fix and a fundamental solution both relieve a symptom; the quick fix's side "
        "effect weakens the fundamental solution, so reliance on the quick fix grows."
    ),
    sources=(SENGE_1990, KIM_ANDERSON_1998),
    motif=Motif(
        roles={"symptom": None, "quick_fix": None, "fundamental": None, "side_effect": None},
        edges=(_e("symptom", "quick_fix", 1), _e("quick_fix", "symptom", -1),
               _e("symptom", "fundamental", 1), _e("fundamental", "symptom", -1),
               _e("quick_fix", "side_effect", 1), _e("side_effect", "fundamental", -1)),
    ),
    remedies=(
        Remedy(
            id="protect_capability", name="Protect the fundamental solution", kind="cut",
            description="Shield the capacity for the fundamental solution from the quick fix's side effect.",
            conditions="The side effect works through a channel that can be blocked.",
            edits=({"op": "remove_edge", "source": "{side_effect}", "target": "{fundamental}"},),
        ),
        Remedy(
            id="limit_quick_fix", name="Use the quick fix without its side effect", kind="cut",
            description="Keep the quick fix only in a form that does not produce the side effect.",
            conditions="Such a form of the quick fix exists.",
            edits=({"op": "remove_edge", "source": "{quick_fix}", "target": "{side_effect}"},),
        ),
    ),
)

LIMITS_TO_GROWTH = Pattern(
    id="limits_to_growth",
    name="Limits to growth",
    description="Action and performance reinforce each other until performance triggers a slowing action.",
    sources=(SENGE_1990, KIM_ANDERSON_1998),
    motif=Motif(
        roles={"action": None, "performance": None, "slowing": None},
        edges=(_e("action", "performance", 1), _e("performance", "action", 1),
               _e("performance", "slowing", 1), _e("slowing", "performance", -1)),
    ),
    remedies=(
        Remedy(
            id="relieve_limit", name="Relieve the limit", kind="cut",
            description="Remove the constraint through which the slowing action holds performance back.",
            conditions="The limiting condition can be changed, not only pushed against.",
            edits=({"op": "remove_edge", "source": "{slowing}", "target": "{performance}"},),
        ),
        Remedy(
            id="build_capacity", name="Build capacity ahead of the limit", kind="add_node",
            description="Invest in capacity as performance grows, so the slowing action weakens.",
            conditions="Capacity can be built in time, before the limit binds.",
            edits=(
                {"op": "add_node", "node": {"id": "{slowing}_capacity", "label": "capacity against {slowing}"}},
                _add_edge("{performance}", "{slowing}_capacity", 1),
                _add_edge("{slowing}_capacity", "{slowing}", -1),
            ),
        ),
    ),
)

LIBRARY: tuple[Pattern, ...] = (TREADMILL, FIXES_THAT_FAIL, SHIFTING_THE_BURDEN, LIMITS_TO_GROWTH)


def get_pattern(pattern_id: str, library: Iterable[Pattern] = LIBRARY) -> Pattern:
    for p in library:
        if p.id == pattern_id:
            return p
    raise KeyError(f"unknown pattern {pattern_id!r}")


def find_patterns(graph: SignedGraph, library: Iterable[Pattern] = LIBRARY) -> list[Match]:
    """Every match of every pattern, sorted by pattern then roles."""
    g = graph.to_networkx()
    out = []
    for pattern in library:
        m = nx.DiGraph()
        for role, kinds in pattern.motif.roles.items():
            m.add_node(role, kinds=kinds)
        for e in pattern.motif.edges:
            m.add_edge(e.source, e.target, sign=e.sign)
        matcher = DiGraphMatcher(
            g, m,
            node_match=lambda gn, mn: mn["kinds"] is None or gn.get("kind") in mn["kinds"],
            edge_match=lambda ge, me: ge["sign"] == me["sign"],
        )
        seen = set()
        for mapping in matcher.subgraph_monomorphisms_iter():
            roles = {role: node for node, role in mapping.items()}
            key = tuple(roles[r] for r in pattern.motif.roles)
            if key not in seen:
                seen.add(key)
                out.append(Match(pattern_id=pattern.id, roles={r: roles[r] for r in pattern.motif.roles}))
    return sorted(out, key=lambda x: (x.pattern_id, tuple(x.roles.values())))


def _fill(value: Any, values: dict[str, Any]) -> Any:
    if isinstance(value, dict):
        return {k: _fill(v, values) for k, v in value.items()}
    if isinstance(value, str):
        if value.startswith("{") and value.endswith("}") and value[1:-1] in values:
            return values[value[1:-1]]
        return value.format(**values)
    return value


def compile_remedy(
    match: Match, remedy_id: str, library: Iterable[Pattern] = LIBRARY, **params: Any
) -> list[Edit]:
    """The edit list for ``remedy_id`` applied to ``match``. Parameters fill the template."""
    pattern = get_pattern(match.pattern_id, library)
    remedy = pattern.remedy(remedy_id)
    values = {**remedy.defaults, **params}
    missing = [p for p in remedy.params if p not in values]
    if missing:
        raise ValueError(f"remedy {remedy_id!r} needs parameter(s): {', '.join(missing)}")
    values.update(match.roles)
    values["_passage"] = remedy.description
    values["_citation"] = f"pattern library: {pattern.id}/{remedy.id}"
    return [_fill(ed, values) for ed in remedy.edits]
