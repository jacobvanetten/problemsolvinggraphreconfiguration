"""Interactive HTML rendering with pyvis."""

from __future__ import annotations

from pathlib import Path

from pyvis.network import Network

from signedgraph.schema import SignedGraph

POSITIVE_COLOR = "#2b8a3e"
NEGATIVE_COLOR = "#c92a2a"


def to_pyvis(graph: SignedGraph) -> Network:
    """Green edges are +1, red dashed edges are -1; hovering an edge shows its passage,
    delay and worth, hovering a node its kind. Delays appear in the label (``+ [2]``); width grows with worth."""
    net = Network(directed=True, height="700px", width="100%", cdn_resources="in_line")
    for n in graph.nodes:
        net.add_node(n.id, label=n.display, title=f"kind: {n.kind}" if n.kind else n.id)
    for e in graph.edges:
        positive = e.sign == 1
        title = e.passage if e.citation is None else f"{e.passage}\n— {e.citation}"
        if e.delay:
            title += f"\ndelay: {e.delay} {graph.time_unit or 'step'}(s)"
        if e.worth is not None:
            title += f"\nworth: {e.worth:g}"
        label = "+" if positive else "−"
        net.add_edge(
            e.source,
            e.target,
            label=f"{label} [{e.delay}]" if e.delay else label,
            width=1 + 2 * min(e.worth, 4.0) if e.worth is not None else 1,
            title=title,
            color=POSITIVE_COLOR if positive else NEGATIVE_COLOR,
            dashes=not positive,
            arrows="to",
        )
    return net


def write_html(graph: SignedGraph, path: str | Path) -> Path:
    path = Path(path)
    path.write_text(to_pyvis(graph).generate_html(), encoding="utf-8")
    return path
