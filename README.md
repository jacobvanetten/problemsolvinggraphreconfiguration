# problemsolvinggraphreconfiguration
Explore problem solving as graph reconfiguration combining LLM and knowledge graphs

## Quick start

```bash
uv sync
uv run pytest
```

```python
from signedgraph import toy_graph, path_signs, net_effect, cycles, flip_report
from signedgraph.viz import write_html

g = toy_graph()
paths = path_signs(g, "rainfall", "hunger")      # each path with sign and passages
net_effect(paths)                                 # NetEffect.MIXED
[(c.nodes, c.polarity) for c in cycles(g)]        # reinforcing / balancing loops
print(flip_report(g, "food_price", "hunger").summary())
write_html(g, "toy.html")                         # interactive pyvis view

# Delays and Plackett-Luce link strengths
from signedgraph import seeded_toy_graph, effect_timeline, format_timeline, delay_report, net_effect_probability
s = seeded_toy_graph()
format_timeline(effect_timeline(s, "improved_seed", "adopter_income"))
# 'positive from t=1 (2 paths), mixed from t=2 (4 paths)'
print(delay_report(s, "improved_seed", "seed_adoption", 4).summary())   # breeders' rights
net_effect_probability(s, "improved_seed", "adopter_income").p_positive_total

# Solution patterns: find the supply treadmill, try a remedy against goals
from signedgraph import NetEffect, find_patterns, compile_remedy, evaluate_edits
matches = find_patterns(s)                         # 3 treadmill matches
premium = [m for m in matches if m.roles["supply"] == "premium_supply"][0]
edits = compile_remedy(premium, "exclusivity", driver="seed_adoption")
print(evaluate_edits(s, edits, {("improved_seed", "adopter_income"): NetEffect.POSITIVE}).summary())
```

See `CLAUDE.md` for schema and analysis conventions.

## Method design lab

`src/lab/` is a simulated team that designs, trials, ranks and integrates reframing methods. See `docs/lab_procedure.md`.

```bash
uv run lab dry-run --dir dry_run_workspace   # full mock run on toy cases (templated content; tests the machinery)
uv run lab estimate --config config.yaml     # call estimate for a real run
```
