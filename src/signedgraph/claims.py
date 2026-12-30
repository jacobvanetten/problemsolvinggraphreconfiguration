"""Claims: the evidence layer that graphs are built from.

A graph holds at most one edge per ordered node pair, but the literature and experts
make many claims about the same pair, and some disagree. Claims are collected here, each
with its own verbatim passage, then checked, merged and resolved into a ``SignedGraph``:

1. ``check_passages``: every passage must occur in its cited document (literature text,
   or an interview transcript for expert claims), after normalising whitespace and quotes.
2. ``rename_nodes``: merge synonyms ("maize price", "grain price" -> ``food_price``).
3. ``conflicts``: pairs with claims of both signs. They are usually context: split a
   node, or pass a resolution to ``build_graph``.
4. ``build_graph``: one edge per pair. Its passage, citation and origin come from the
   best-ranked claim (literature, then expert, then hypothesis); its delay is the lower
   median of the claimed delays (0 if none). All claims stay retrievable with
   ``claims_for_edge``.
"""

from __future__ import annotations

import re
import statistics
from collections.abc import Iterable, Mapping
from typing import Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from signedgraph.schema import Node, Origin, Sign, SignedEdge, SignedGraph

ORIGIN_RANK: dict[str, int] = {"literature": 0, "expert": 1, "hypothesis": 2}
Resolution = Literal[1, -1, "drop"]


class Claim(BaseModel):
    """One source's statement that ``source`` changes ``target`` with ``sign``.

    ``context`` records the conditions the source states ("in thin markets"); ``delay``
    is the claimed lag in the graph's time unit, if the source gives one.
    """

    model_config = ConfigDict(frozen=True)

    source: str = Field(min_length=1)
    target: str = Field(min_length=1)
    sign: Sign
    passage: str = Field(min_length=1)
    origin: Origin
    citation: str | None = None
    context: str | None = None
    delay: int | None = Field(default=None, ge=0)

    @property
    def key(self) -> tuple[str, str]:
        return (self.source, self.target)


class PassageCheck(BaseModel):
    model_config = ConfigDict(frozen=True)

    claim: Claim
    status: Literal["verified", "not_found", "no_document"]


class Conflict(BaseModel):
    """Claims of both signs about the same pair."""

    model_config = ConfigDict(frozen=True)

    source: str
    target: str
    positive: tuple[Claim, ...]
    negative: tuple[Claim, ...]


_QUOTES = str.maketrans({"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"', "\u2013": "-", "\u2014": "-"})


def normalise_text(text: str) -> str:
    """Collapse whitespace and unify curly quotes and dashes, for passage matching."""
    return re.sub(r"\s+", " ", text.translate(_QUOTES)).strip()


def check_passages(claims: Iterable[Claim], documents: Mapping[str, str]) -> list[PassageCheck]:
    """Check each claim's passage against ``documents[claim.citation]``."""
    out = []
    for c in claims:
        doc = documents.get(c.citation) if c.citation is not None else None
        if doc is None:
            status = "no_document"
        elif normalise_text(c.passage) in normalise_text(doc):
            status = "verified"
        else:
            status = "not_found"
        out.append(PassageCheck(claim=c, status=status))
    return out


def rename_nodes(claims: Iterable[Claim], mapping: Mapping[str, str]) -> tuple[Claim, ...]:
    """Merge node ids (synonyms). A claim whose ends merge into one node is an error."""
    out = []
    for c in claims:
        s, t = mapping.get(c.source, c.source), mapping.get(c.target, c.target)
        if s == t:
            raise ValueError(f"renaming makes {c.source}->{c.target} a self-loop on {s!r}")
        out.append(c.model_copy(update={"source": s, "target": t}))
    return tuple(out)


def _by_pair(claims: Iterable[Claim]) -> dict[tuple[str, str], list[Claim]]:
    groups: dict[tuple[str, str], list[Claim]] = {}
    for c in claims:
        groups.setdefault(c.key, []).append(c)
    return dict(sorted(groups.items()))


def _rank(c: Claim) -> tuple[int, str, str]:
    return (ORIGIN_RANK[c.origin], c.citation or "", c.passage)


def conflicts(claims: Iterable[Claim]) -> list[Conflict]:
    out = []
    for (s, t), group in _by_pair(claims).items():
        pos = tuple(sorted((c for c in group if c.sign == 1), key=_rank))
        neg = tuple(sorted((c for c in group if c.sign == -1), key=_rank))
        if pos and neg:
            out.append(Conflict(source=s, target=t, positive=pos, negative=neg))
    return out


def claims_for_edge(claims: Iterable[Claim], source: str, target: str) -> list[Claim]:
    return sorted((c for c in claims if c.key == (source, target)), key=_rank)


def build_graph(
    claims: Iterable[Claim],
    nodes: Iterable[Node] = (),
    resolutions: Mapping[tuple[str, str], Resolution] | None = None,
    time_unit: str | None = None,
) -> SignedGraph:
    """One edge per pair. Every conflict needs a resolution: the sign to keep, or ``"drop"``."""
    resolutions = resolutions or {}
    groups = _by_pair(claims)
    unresolved = [f"{s}->{t}" for (s, t), g in groups.items() if len({c.sign for c in g}) > 1 and (s, t) not in resolutions]
    if unresolved:
        raise ValueError(f"conflicting claims need a resolution: {', '.join(unresolved)}")

    edges = []
    for key, group in groups.items():
        res = resolutions.get(key)
        if res == "drop":
            continue
        kept = [c for c in group if res is None or c.sign == res]
        if not kept:
            raise ValueError(f"resolution {res} for {key[0]}->{key[1]} keeps no claim")
        best = min(kept, key=_rank)
        delays = [c.delay for c in kept if c.delay is not None]
        edges.append(
            SignedEdge(
                source=best.source,
                target=best.target,
                sign=best.sign,
                passage=best.passage,
                citation=best.citation,
                origin=best.origin,
                delay=statistics.median_low(delays) if delays else 0,
            )
        )

    node_list = list(nodes)
    known = {n.id for n in node_list}
    for e in edges:
        for end in e.key:
            if end not in known:
                node_list.append(Node(id=end))
                known.add(end)
    return SignedGraph(nodes=tuple(node_list), edges=tuple(edges), time_unit=time_unit)


def claims_dataframe(claims: Iterable[Claim]) -> pd.DataFrame:
    return pd.DataFrame([c.model_dump() for c in claims], columns=list(Claim.model_fields))


def claims_from_dataframe(df: pd.DataFrame) -> tuple[Claim, ...]:
    """Read claims from a table (e.g. a CSV kept by the team); empty cells use defaults."""
    records = df.astype(object).where(pd.notna(df), None).to_dict(orient="records")
    return tuple(Claim.model_validate({k: v for k, v in r.items() if v is not None}) for r in records)
