"""Edge strengths as Plackett-Luce worths, propagated through paths by Monte Carlo.

Model
-----
An edge's ``worth`` w is its strength as an elasticity, relative to an anchor link of
worth 1 (proportional pass-through: a 10% change in source gives a 10% change in target).
Its latent log-strength is ``log w + b * G`` with G a Gumbel variable centred on its
median, so an edge's median strength is exactly w. This is the random utility model
behind Plackett-Luce: P(e stronger than f) = v_e / (v_e + v_f) with judged worths
v = w ** (1 / b).

The scale b (``SignedGraph.strength_scale``) matters because Plackett-Luce log-worths
are in units of the judges' noise: consistent judges spread worths further apart than
noisy ones. With one anchor b = 1 is assumed. With two or more anchors of known
elasticity (``calibrate_anchors``), b is fitted so worths become elasticities.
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
from collections.abc import Mapping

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
    return draws + graph.strength_scale * (rng.gumbel(size=draws.shape) - GUMBEL_MEDIAN)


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


ELICITATION_CRITERION = (
    "Strength of the effect: how large a change in the target a 10% change in the source "
    "causes (its elasticity), whatever its direction."
)


class Calibration(BaseModel):
    """Map from fitted log-worth to log-elasticity: ``log elasticity = intercept + scale * log_worth``.

    ``residuals`` (per anchor, in log-elasticity) are 0 with two anchors; with three or
    more they show whether the judges' scale is consistent across the range.
    """

    model_config = ConfigDict(frozen=True)

    scale: float
    intercept: float
    residuals: dict[str, float]


def calibrate_anchors(log_worths: Mapping[str, float], elasticities: Mapping[str, float]) -> Calibration:
    """Fit the calibration from anchor units' log-worths and their known elasticities.

    One anchor fixes only the intercept (scale 1). Two or more fit both by least squares;
    a non-positive scale means the judges ranked the anchors against their known order.
    """
    if not elasticities:
        raise ValueError("at least one anchor is needed")
    missing = sorted(set(elasticities) - set(log_worths))
    if missing:
        raise ValueError(f"anchor units not in worths: {', '.join(missing)}")
    if any(e <= 0 for e in elasticities.values()):
        raise ValueError("anchor elasticities must be positive")
    units = list(elasticities)
    x = np.array([log_worths[u] for u in units])
    y = np.log([elasticities[u] for u in units])
    if len(units) == 1:
        scale, intercept = 1.0, float(y[0] - x[0])
    else:
        if np.ptp(x) == 0:
            raise ValueError("anchors have equal log-worths; the scale cannot be fitted")
        scale, intercept = (float(v) for v in np.polyfit(x, y, 1))
        if scale <= 0:
            raise ValueError(f"fitted scale {scale:.3g} <= 0: judges ranked the anchors against their known order")
    res = {u: float(yi - (intercept + scale * xi)) for u, xi, yi in zip(units, x, y)}
    return Calibration(scale=scale, intercept=intercept, residuals=res)


def worths_from_tricot(
    graph: SignedGraph,
    worths: pd.DataFrame,
    anchor: str | Mapping[str, float],
    criterion: str | None = None,
    unit_ids: dict[str, tuple[str, str]] | None = None,
) -> SignedGraph:
    """Attach worths from a tricot-ranking ``worths.csv`` to the graph's edges.

    Units are edges, identified as ``"source->target"`` unless ``unit_ids`` maps unit ids
    to edge keys. ``anchor`` is either the unit id of one reference link (elasticity 1), or
    a mapping ``{unit_id: known elasticity}`` of two or more anchors, which also fits the
    graph's ``strength_scale`` (see :func:`calibrate_anchors`). Each worth becomes
    ``exp(intercept + scale * log_worth)``; its standard error is
    ``scale * sqrt(quasi_var + quasi_var_ref)``, with ``ref`` the first anchor
    (quasi-variances approximate the variance of a difference; the uncertainty of the
    fitted scale is ignored). Edges without a unit keep their current worth.
    """
    anchors = {anchor: 1.0} if isinstance(anchor, str) else dict(anchor)
    df = worths
    if "criterion" in df.columns:
        if criterion is None:
            if df["criterion"].nunique() > 1:
                raise ValueError("worths cover several criteria; pass criterion=")
        else:
            df = df[df["criterion"] == criterion]
    rows = {str(r.unit_id): r for r in df.itertuples()}
    missing = [a for a in anchors if a not in rows]
    if missing:
        raise ValueError(f"anchor unit {missing[0]!r} not in worths")
    keys = unit_ids or {f"{e.source}->{e.target}": e.key for e in graph.edges}
    unknown = sorted(set(rows) - set(keys) - set(anchors))
    if unknown:
        raise ValueError(f"worth units match no edge: {', '.join(unknown)}")

    cal = calibrate_anchors({u: rows[u].log_worth for u in anchors}, anchors)
    ref = rows[next(iter(anchors))]
    out = graph.model_copy(update={"strength_scale": cal.scale})
    for unit, r in rows.items():
        if unit in anchors:
            continue
        out = out.with_edge_changes(
            *keys[unit],
            worth=math.exp(cal.intercept + cal.scale * r.log_worth),
            log_worth_se=cal.scale * math.sqrt(r.quasi_var + ref.quasi_var),
        )
    return out


def elicitation_units(
    graph: SignedGraph,
    anchors: Mapping[str, str],
    edges: list[tuple[str, str]] | None = None,
) -> pd.DataFrame:
    """A tricot ``units.csv`` table (``unit_id, title, text``) for eliciting edge strengths.

    One unit per edge (all edges unless ``edges`` is given), with id ``"source->target"``
    as :func:`worths_from_tricot` expects, plus one unit per anchor
    (``{unit_id: text}``, e.g. ``{"anchor_1": "A 10% rise in X raises Y by 10%."}``).
    Judge them on :data:`ELICITATION_CRITERION`.
    """
    label = {n.id: n.display for n in graph.nodes}
    rows = []
    for key in edges or [e.key for e in graph.edges]:
        e = graph.edge(*key)
        verb = "raises" if e.sign == 1 else "lowers"
        cite = f" ({e.citation})" if e.citation else ""
        rows.append(
            {
                "unit_id": f"{e.source}->{e.target}",
                "title": f"{label[e.source]} {verb} {label[e.target]}",
                "text": (
                    f"More {label[e.source]} {verb} {label[e.target]}.\n"
                    f"How large is the change in {label[e.target]} after a 10% change in {label[e.source]}?\n"
                    f'Evidence{cite}: "{e.passage}"'
                ),
            }
        )
    for unit, text in anchors.items():
        rows.append({"unit_id": unit, "title": f"Reference link {unit}", "text": text})
    return pd.DataFrame(rows, columns=["unit_id", "title", "text"])
