"""Small hand-built graphs used in tests and examples.

Structure of ``toy_graph()`` (signs in brackets):

    rainfall -[+]-> crop_yield -[-]-> food_price -[+]-> hunger
    rainfall -[+]-> flooding   -[+]-> hunger
    hunger -[-]-> labour_productivity -[+]-> crop_yield          (reinforcing loop R1)
    food_price -[+]-> farm_income -[+]-> fertiliser_use -[+]-> crop_yield  (balancing loop B1)

So ``rainfall`` has a *mixed* effect on ``hunger`` (via yields: -, via floods: +).
All baseline delays are 0.

``seeded_toy_graph()`` adds an improved seed variety. Its early adopters are a separate
actor from farmers in general (``farm_income``): they get more and better grain at once,
but the variety spreads to other growers after a delay (``seed_adoption``), and that
spread erodes their gains through two price routes (delays in seasons, in brackets):

    improved_seed -[+](1)-> adopter_yield -[+]-> adopter_income
    improved_seed -[+](1)-> adopter_quality -[+]-> adopter_price -[+]-> adopter_income
    improved_seed -[+](2)-> seed_adoption -[+]-> premium_supply -[-]-> premium_price -[+]-> adopter_price
                            seed_adoption -[+]-> crop_yield  (... -[-]-> food_price -[+]-> adopter_price)

Early adopters are too few to move prices themselves, so only the spread feeds supply.
The seed's effect on ``adopter_income`` is positive from t=1 and mixed from t=2; on
``hunger`` it is negative from t=2. Breeders' rights or patents that slow the spread are
modelled as extra delay on ``improved_seed -> seed_adoption`` (see ``delay_report``):
they lengthen the adopters' exclusive window and postpone the fall in hunger. The new
nodes add no loops and change no baseline effects.

Passages, worths and delays are illustrative, not taken from a real corpus. Worths are
relative to an anchor link of worth 1 (proportional pass-through).
"""

from signedgraph.schema import Node, SignedEdge, SignedGraph

TIME_UNIT = "season"

# (source, target, sign, worth, delay, passage)
_EDGES = [
    ("rainfall", "crop_yield", 1, 1.0, 0, "Good rains in the spring raised the harvest well above the five-year average."),
    ("crop_yield", "food_price", -1, 1.0, 0, "Abundant harvests pushed grain prices down in every regional market."),
    ("food_price", "hunger", 1, 1.0, 0, "When prices climbed, poorer households cut meals and hunger spread."),
    ("rainfall", "flooding", 1, 1.0, 0, "Heavy rain swelled the river until it burst its banks."),
    ("flooding", "hunger", 1, 0.5, 0, "Floods destroyed stored grain, leaving families without food."),
    ("hunger", "labour_productivity", -1, 0.5, 0, "Hungry workers could not sustain a full day in the fields."),
    ("labour_productivity", "crop_yield", 1, 0.5, 0, "Where labourers worked longer, more of the crop was brought in."),
    ("food_price", "farm_income", 1, 1.0, 0, "Higher grain prices lifted what farmers earned per sack."),
    ("farm_income", "fertiliser_use", 1, 0.7, 0, "With money in hand, farmers bought more fertiliser."),
    ("fertiliser_use", "crop_yield", 1, 0.5, 0, "Fertilised plots yielded noticeably more grain."),
]

_SEED_EDGES = [
    ("improved_seed", "adopter_yield", 1, 2.0, 1,
     "Early adopters who sowed the new variety harvested markedly more grain per hectare."),
    ("improved_seed", "adopter_quality", 1, 1.5, 1,
     "Their grain was also fuller and cleaner than the old landrace."),
    ("adopter_quality", "adopter_price", 1, 1.0, 0,
     "Buyers paid early adopters a better price per sack for the higher-quality grain."),
    ("adopter_yield", "adopter_income", 1, 1.0, 0, "With more sacks to sell, adopting households earned more."),
    ("adopter_price", "adopter_income", 1, 1.0, 0, "A better price per sack raised adopters' earnings."),
    ("improved_seed", "seed_adoption", 1, 1.0, 2,
     "Within two seasons neighbours had obtained the variety and were sowing it too."),
    ("seed_adoption", "crop_yield", 1, 1.5, 0, "As the variety spread, the district's harvest grew."),
    ("seed_adoption", "premium_supply", 1, 1.0, 0, "Now much more of the higher-quality grain reached the market."),
    ("premium_supply", "premium_price", -1, 0.8, 0, "With premium grain plentiful, its price fell."),
    ("premium_price", "adopter_price", 1, 0.5, 0,
     "What early adopters received for premium grain tracked the premium price."),
    ("food_price", "adopter_price", 1, 0.7, 0,
     "Adopters still sold at the going market rate, plus their quality premium."),
]


def _build(edges: list[tuple[str, str, int, float, int, str]]) -> SignedGraph:
    ids = sorted({end for s, t, *_ in edges for end in (s, t)})
    return SignedGraph(
        nodes=tuple(Node(id=i, label=i.replace("_", " ")) for i in ids),
        edges=tuple(
            SignedEdge(source=s, target=t, sign=sign, worth=w, delay=d, passage=p, citation="toy corpus")
            for s, t, sign, w, d, p in edges
        ),
        time_unit=TIME_UNIT,
    )


def toy_graph() -> SignedGraph:
    return _build(_EDGES)


def seeded_toy_graph() -> SignedGraph:
    """``toy_graph()`` plus an improved seed whose spread erodes early adopters' gains."""
    return _build(_EDGES + _SEED_EDGES)
