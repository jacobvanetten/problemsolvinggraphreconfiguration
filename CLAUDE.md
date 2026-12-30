# CLAUDE.md

Signed directed graphs of causal claims, each claim traceable to the text passage it
came from. Used to explore problem solving as graph reconfiguration: what changes in
the system's behaviour when one claim (edge sign) is reversed.

## Tooling

- Python >= 3.12, managed with **uv**. Never use `pip install` directly.
  - `uv sync` — install deps into `.venv`
  - `uv run pytest` — run tests (must pass before committing)
  - `uv add <pkg>` / `uv add --dev <pkg>` — add dependencies (updates `uv.lock`; commit it)
- Runtime deps: networkx, pydantic, pyvis, pandas, numpy, scipy, pyyaml, jinja2, anthropic. Dev: pytest.
- Two packages in `src/` (src layout): `signedgraph` and `lab`; tests in `tests/`.
- `uv run pytest -m "not slow"` is the fast suite (~30 s); plain `uv run pytest` also runs the full mock pipeline (minutes).

## Layout

| Module | Purpose |
|---|---|
| `schema.py` | Pydantic models `Node`, `SignedEdge`, `SignedGraph`; networkx and pandas conversion |
| `claims.py` | Evidence layer: `Claim`s from literature and experts, `check_passages`, `rename_nodes`, `conflicts`, `build_graph` |
| `analysis.py` | `path_signs`, `net_effect`, `cycles`, `cycles_dataframe`, `flip_report`; timing: `effect_timeline`, `effect_at`, `delay_report` |
| `strength.py` | Plackett-Luce edge worths: `net_effect_probability`, `probability_timeline`; elicitation: `elicitation_units`, `calibrate_anchors`, `worths_from_tricot` |
| `edits.py` | Dict edits (`apply_edits`) and `evaluate_edits`: goals before/after, loops added/removed |
| `patterns.py` | Solution-pattern library (`LIBRARY`): motifs with typed roles, `find_patterns`, remedies via `compile_remedy` |
| `viz.py` | pyvis rendering (`to_pyvis`, `write_html`) |
| `toy.py` | `toy_graph()` — the small reference graph; `seeded_toy_graph()` — the same plus an improved seed, its spread (`seed_adoption`), and actors: early adopters, the breeder (with a `breeders_rights` lever and an innovation loop) and consumers; `pest_toy_graph()` — pests, spraying, IPM and soil fertility, with one match of each system archetype |

## Schema conventions

- **`SignedGraph` is the source of truth.** It is an immutable pydantic model; networkx
  graphs are derived views (`to_networkx()`), built on demand and never stored.
- **Edges**: `SignedEdge(source, target, sign, passage, citation=None, origin="hypothesis", delay=0, worth=None, log_worth_se=None)`.
  - `source` / `target` are **node ids** (graph endpoints), not bibliographic sources.
  - `sign` is exactly `+1` or `-1` (`Sign = Literal[1, -1]`). `+1`: more source → more
    target. `-1`: more source → less target. No zero. Strength never goes in the sign.
  - `delay` is a non-negative integer number of time steps; the unit is `SignedGraph.time_unit`.
  - `worth` (optional, > 0) is the edge's strength as a Plackett-Luce worth **relative to an
    anchor link of worth 1** (proportional pass-through, elasticity 1). Elicit worths as
    elasticities (unit-free) with the anchor link included in the comparisons, then load
    them with `worths_from_tricot`. `log_worth_se` is the standard error of `log(worth)`.
  - `passage` is required and non-empty: the verbatim text the claim was taken from.
    Never invent or paraphrase passages; bibliographic info goes in `citation`.
  - `origin` is `literature`, `expert` or `hypothesis` (the default: untested, including all
    toy edges). An expert's own words (transcript or written reasons) are the passage, with a
    citation such as `"expert elicitation, E07, 2027-01"`.
- **Nodes**: `Node(id, label=None, kind=None)`; `kind` is a free-form type (`supply`,
  `price`, `income`, `welfare`, `policy`, ...) used by pattern roles.
- **Graph invariants** (enforced by a validator): unique node ids, every edge endpoint is
  a declared node, at most one edge per ordered pair, no self-loops. Contradictory claims
  about the same pair must be resolved before building the graph, not stored as two edges.
- **Immutability**: all models are `frozen=True`. To change a graph, build a new one
  (`graph.with_flipped_edge(u, v)`, `graph.with_delayed_edge(u, v, extra)`,
  `graph.with_edge_changes(u, v, **fields)`). `model_copy(update=...)` skips validation:
  use `SignedEdge.updated(...)` to change edge fields.
- In networkx views, edge attributes are the edge fields other than `source`/`target`;
  node attribute is `label`; graph attribute is `time_unit`.
- Node ids are `snake_case` strings; `label` is optional human-readable text.

## Evidence conventions (claims)

- Data come from literature and expert elicitation as `Claim`s (many per node pair), never
  straight into edges. Order: `check_passages` against the cited documents (passages must
  occur verbatim after whitespace/quote normalisation), `rename_nodes` to merge synonyms,
  `conflicts`, then `build_graph`.
- Conflicting signs are not averaged: `build_graph` refuses until each conflict has a
  resolution (the sign to keep, or `"drop"`). Contradictions are usually context: prefer
  splitting a node and renaming the claims.
- The edge takes passage, citation and origin from the best-ranked claim (literature >
  expert > hypothesis, then citation); its delay is the lower median of claimed delays.
  The claims stay the record: `claims_for_edge`. Store claims as a table
  (`claims_dataframe` / `claims_from_dataframe`).

## Analysis conventions

- Sign of a path or cycle = **product** of its edge signs.
- Only **simple** paths and cycles are enumerated (networkx `all_simple_paths`,
  `simple_cycles`). This is exponential in the worst case — fine for tens of nodes.
  Use `cutoff` on `path_signs` for bigger graphs; do not silently add caching or sampling.
- `NetEffect` of A on B across all paths: `positive` (all +), `negative` (all −),
  `mixed` (both — ambiguous, don't collapse it into a sum), `none` (no path).
- Cycle polarity: sign +1 → `reinforcing`, sign −1 → `balancing`.
- Cycles are reported in canonical rotation (start at the lexicographically smallest
  node id, first node not repeated at the end).
- All list outputs are deterministically sorted (length, then node tuple) so tests can
  compare exact lists.
- `flip_report(graph, u, v)` reports: every cycle through the edge (each flips polarity),
  and every node pair whose `NetEffect` changes. Pairs that stay `mixed` are omitted even
  if some of their paths flipped. It also exposes `summary()` and
  `effect_changes_dataframe()`.
- Results are pydantic models; tabular views are pandas DataFrames (`*_dataframe`).

## Timing conventions

- Path and cycle delay = **sum** of edge delays. A path has *arrived* at time `t` when its
  delay ≤ `t`, with time counted from the change in its first node.
- `effect_timeline(graph, a, b)` gives one `EffectStep(time, effect, n_paths)` per distinct
  path delay; each step holds until the next, and the last is the steady state.
- Delaying an edge is a reconfiguration move like flipping: `delay_report(graph, u, v, extra)`
  lists the pairs whose timeline changes and the cycles through the edge. Exclusivity
  (breeders' rights, patents) is modelled as extra delay on the edge that spreads the
  benefit to others.
- Loops are not simulated over time (no dynamics); only simple paths and their delays.

## Strength conventions

- Latent log-strength of an edge = `log(worth)` + `strength_scale` × Gumbel noise centred on
  its median, so an edge's median strength is its worth and P(e stronger than f) =
  v_e / (v_e + v_f) with judged worths v = w^(1/scale) (scale 1: plain Plackett-Luce).
- **Elicit with two or more anchor links of known elasticity** (e.g. 1 and 0.1).
  Plackett-Luce log-worths are in units of the judges' noise, so one anchor fixes only the
  origin; `calibrate_anchors` fits the scale that turns log-worths into log-elasticities
  and sets `SignedGraph.strength_scale`. With three or more anchors its residuals test
  whether the judges' scale is consistent. Published elasticities make good anchors.
- `elicitation_units(graph, anchors)` writes the tricot `units.csv` (edge units named
  `"source->target"`, plus the anchors); judge them on `ELICITATION_CRITERION`.
  With `log_worth_se`, `log(worth)` is also drawn from a normal (estimation error).
- Strengths multiply along a path (elasticities chain). Every draw samples each edge once
  and reuses it in all paths through it.
- `net_effect_probability` reports P(net effect > 0) under two rules: `total` (signed sum
  of path strengths, the default reading) and `strongest` (sign of the strongest path),
  plus the median total effect. It replaces `mixed` with a probability; it does not
  replace `NetEffect`, which stays the structural answer.
- Sampling is seeded (`seed=0`, `n_samples=20_000` by default) so results are reproducible.
  Tests of probabilities use exact properties (Plackett-Luce pairwise formula, symmetry,
  certainty when all paths share a sign) or tolerances, never values copied from output.
- Every edge on the paths used must have a worth, or a `ValueError` names the missing ones.

## Edits and solution patterns

- Every change to a graph for problem solving is an edit list (`{"op": ...}` dicts, ops:
  `add_node`, `remove_node`, `add_edge`, `remove_edge`, `update_edge`, `flip_edge`,
  `delay_edge`), mirroring `lab.toolkit.edits` but independent of it. A named remedy and
  its hand-written edits must give the same `EditReport`.
- `evaluate_edits(graph, edits, goals)` takes goals as `{(source, target): NetEffect}` and
  checks steady-state net effects (timelines included), plus loops created or removed (a
  loop whose sign changes counts as both).
- A `Pattern` = `Motif` (roles, each limited to node kinds or `None`, and signed edges) +
  `Remedy` templates (`{role}` / `{param}` placeholders) + `sources`. Roles match on kinds,
  so typed roles need `Node.kind` set.
- `find_patterns(graph, max_length=k)`: each motif link matches a simple path of 1..k edges
  whose sign product is the link's sign (default k=1: direct edges). Path interiors avoid
  role nodes and are disjoint between links. Each role assignment × path choice is its own
  `Match` (`roles`, `links`); expect several readings of one structure, and list them in
  tests by hand.
- A remedy op on a motif link (`{"op": "remove_edge", "link": "a->b", "at": "first"|"last"}`)
  acts on one edge of the matched path; override with `compile_remedy(..., link_edges=...)`.
- Library text is our own summary of the cited sources, never a quotation. Edges added by
  a remedy are `origin="hypothesis"`, with the remedy description as passage and citation
  `"pattern library: <pattern>/<remedy>"`; they need evidence before they count.
- The library: `treadmill` (Cochrane 1958; remedies `price_floor`, `new_market`,
  `exclusivity`, `supply_management`, `value_addition`) and the archetypes
  `fixes_that_fail`, `shifting_the_burden`, `limits_to_growth` (Senge 1990; Kim & Anderson
  1998). New patterns get tests on a small hand-built graph that contains the motif;
  `pest_toy_graph()` is the worked case for the archetypes.

## Visualisation

`viz.to_pyvis`: green solid edges = +1, red dashed edges = −1, edge hover shows the
passage (and citation), delay and worth; delays appear in the label (`+ [2]`) and line
width grows with worth. Generated `.html` files are git-ignored.

## Tests

- Tests use `toy_graph()`, `seeded_toy_graph()` and `pest_toy_graph()`; their structure, delays and
  illustrative worths are documented in `toy.py`. The baseline has one
  reinforcing loop (via hunger/labour), one balancing loop (via farm income/fertiliser),
  and a mixed effect of `rainfall` on `hunger`. If you change it, update the expected
  values in tests deliberately rather than regenerating them from output.
- Every new analysis function gets tests with hand-checked expected values on the toy
  graph plus edge cases (no path, unknown node, acyclic graph).

## Method design lab (`src/lab/`)

Simulated multidisciplinary team designs, trials, ranks and integrates reframing methods (spec: `reframing_step_spec.md` v0.2).
Operating procedure: `docs/lab_procedure.md`. Entry point: `uv run lab ...` (`dry-run`, `run`, `resume`, `phase`, `status`, `estimate`).

- Independent of `signedgraph`: it uses its own exchange-network schema (`lab/schemas.py`, `lab/toolkit/`).
- Every LLM call goes through `lab/llm.py` (`LLM.call`): persona, task, context bundle, schema; JSON validated with pydantic,
  one retry with the error, then `LabError`. `backend: mock` (`lab/mock.py`) is deterministic and templated: it exercises tool use
  against the real network, the validators and the ranking bridge, but its content and its random judgements carry no information.
- State is files under `runs/<run_id>/`; phases are `lab/phases/p0..p10`. A finished phase writes `state/p<n>.done`.
  Files marked `source: human` are never overwritten (`Run.write_text`).
- Ranking calls the `tricot-ranking` skill CLI (`ranking/tricot_bridge.py`); it is never reimplemented. Raw judgements are purged only after Phase 7.
- Case B is sealed (`cases/seal.py`) until Phase 9: the adapter refuses any prompt containing its text.
- Operators compile to edit lists and go through `apply_edits`, so a named operator and its hand-written edits give the same report.
- Toy fixtures (`tests/fixtures/`, `lab/data/toy_cases/`) are illustrative; all their edges are `hypothesis`. Changing them means updating hand-checked test values.
