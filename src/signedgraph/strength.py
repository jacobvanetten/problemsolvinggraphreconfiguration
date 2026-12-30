"""Edge strengths as Plackett-Luce worths, propagated through paths by Monte Carlo.

Model
-----
An edge's ``worth`` w is a Plackett-Luce worth relative to an anchor link of worth 1
(proportional pass-through: a 10% change in source gives a 10% change in target).
Its latent log-strength is ``log w + G`` with G a Gumbel variable, which is the random
utility model behind Plackett-Luce: P(edge e is stronger than edge f) = w_e / (w_e + w_f).
G is centred on its median, so an edge's median strength is exactly w (anchor: 1).
If ``log_worth_se`` is set, ``log w`` itself is also drawn from N(log w, se^2) to carry
the estimation uncertainty of the worth.

Strengths are read as elasticities, so along a path they multiply (log-strengths add).
Paths share edges, so each draw samples every edge once and reuses it in all paths.
Two rules combine the paths from ``source`` to ``target``:

- **total**: the signed sum of path strengths (linear path analysis); the default.
- **strongest**: the sign of the strongest path.

Each gives the probability that the net effect is positive. Sampling is seeded, so
results are reproducible. Loops are not propagated (simple paths only, as elsewhere).
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict

from signedgraph.analysis import arrived, path_signs
from signedgraph.schema import SignedGraph

DEFAULT_SAMPLES = 20_000
GUMBEL_MEDIAN = -math.log(math.log(2))


class EffectProbability(BaseModel):
    """Probability that ``source`` raises ``target``, from ``n_samples`` seeded draws.

    Probabilities and ``median_total`` are ``None`` when no path has arrived.
    ``median_total`` is the median signed total effect as an elasticity (anchor = 1).
    """

    model_config = ConfigDict(frozen=True)

    source: str
    target: str
    time: int | None
    n_paths: int
    p_positive_total: float | None
    p_positive_strongest: float | None
    median_total: float | None
    n_samples: int
    seed: int


def sample_log_strengths(
    graph: SignedGraph,
    edges: list[tuple[str, str]],
    n_samples: int,
    rng: np.random.Generator,
    estimation_error: bool = True,
) -> np.ndarray:
    """Draw latent log-strengths, shape ``(n_samples, len(edges))``. Every edge needs a worth."""
    objs = [graph.edge(*e) for e in edges]
    missing = [f"{o.source}->{o.target}" for o in objs if o.worth is None]
    if missing:
        raise ValueError(f"edges without a worth: {', '.join(missing)}")
    loc = np.log([o.worth for o in objs])
    se = np.array([o.log_worth_se or 0.0 for o in objs])
    draws = np.broadcast_to(loc, (n_samples, len(edges))).copy()
    if estimation_error:
        draws += rng.normal(size=draws.shape) * se
    return draws + rng.gumbel(size=draws.shape) - GUMBEL_MEDIAN


def net_effect_probability(
    graph: SignedGraph,
    source: str,
    target: str,
    time: int | None = None,
    n_samples: int = DEFAULT_SAMPLES,
    seed: int = 0,
    estimation_error: bool = True,
    cutoff: int | None = None,
) -> EffectProbability:
    """P(net effect of ``source`` on ``target`` > 0), over paths arrived by ``time`` (all if None)."""
    paths = path_signs(graph, source, target, cutoff)
    if time is not None:
        paths = arrived(paths, time)
    base = dict(source=source, target=target, time=time, n_paths=len(paths), n_samples=n_samples, seed=seed)
    if not paths:
        return EffectProbability(**base, p_positive_total=None, p_positive_strongest=None, median_total=None)

    edges = sorted({e for p in paths for e in p.edges})
    col = {e: i for i, e in enumerate(edges)}
    logs = sample_log_strengths(graph, edges, n_samples, np.random.default_rng(seed), estimation_error)
    lp = np.stack([logs[:, [col[e] for e in p.edges]].sum(axis=1) for p in paths], axis=1)
    signs = np.array([p.sign for p in paths])

    def log_sum(mask: np.ndarray) -> np.ndarray:
        return np.logaddexp.reduce(lp[:, mask], axis=1) if mask.any() else np.full(n_samples, -np.inf)

    pos, neg = log_sum(signs > 0), log_sum(signs < 0)
    total = np.exp(pos) - np.exp(neg)
    strongest = signs[lp.argmax(axis=1)]
    return EffectProbability(
        **base,
        p_positive_total=float((pos > neg).mean()),
        p_positive_strongest=float((strongest > 0).mean()),
        median_total=float(np.median(total)),
    )


def probability_timeline(
    graph: SignedGraph,
    source: str,
    target: str,
    n_samples: int = DEFAULT_SAMPLES,
    seed: int = 0,
    estimation_error: bool = True,
    cutoff: int | None = None,
) -> list[EffectProbability]:
    """:func:`net_effect_probability` at each distinct path delay (each arrival time)."""
    times = sorted({p.delay for p in path_signs(graph, source, target, cutoff)})
    return [
        net_effect_probability(graph, source, target, t, n_samples, seed, estimation_error, cutoff)
        for t in times
    ]


def probabilities_dataframe(results: list[EffectProbability]) -> pd.DataFrame:
    return pd.DataFrame([r.model_dump() for r in results], columns=list(EffectProbability.model_fields))


def worths_from_tricot(
    graph: SignedGraph,
    worths: pd.DataFrame,
    anchor: str,
    criterion: str | None = None,
    unit_ids: dict[str, tuple[str, str]] | None = None,
) -> SignedGraph:
    """Attach worths from a tricot-ranking ``worths.csv`` to the graph's edges.

    Units are edges, identified as ``"source->target"`` unless ``unit_ids`` maps unit ids
    to edge keys. ``anchor`` is the unit id of the reference link (worth 1); every worth is
    rescaled as ``exp(log_worth - log_worth_anchor)``, and its standard error is
    ``sqrt(quasi_var + quasi_var_anchor)`` (quasi-variances approximate the variance of
    a difference). Edges without a unit keep their current worth.
    """
    df = worths
    if "criterion" in df.columns:
        if criterion is None:
            if df["criterion"].nunique() > 1:
                raise ValueError("worths cover several criteria; pass criterion=")
        else:
            df = df[df["criterion"] == criterion]
    rows = {str(r.unit_id): r for r in df.itertuples()}
    if anchor not in rows:
        raise ValueError(f"anchor unit {anchor!r} not in worths")
    keys = unit_ids or {f"{e.source}->{e.target}": e.key for e in graph.edges}
    unknown = sorted(set(rows) - set(keys) - {anchor})
    if unknown:
        raise ValueError(f"worth units match no edge: {', '.join(unknown)}")

    a = rows[anchor]
    out = graph
    for unit, r in rows.items():
        if unit == anchor:
            continue
        out = out.with_edge_changes(
            *keys[unit],
            worth=math.exp(r.log_worth - a.log_worth),
            log_worth_se=math.sqrt(r.quasi_var + a.quasi_var),
        )
    return out
