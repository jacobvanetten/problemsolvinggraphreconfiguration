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
``hunger`` it is negative from t=2.

Two more actors complete the picture. The **breeder** earns from seed sales and the
spread, and reinvests royalties in breeding, which yields better varieties four seasons
later (a reinforcing innovation loop). **Consumers** gain from cheaper grain and from more
premium grain on sale. ``breeders_rights`` is a policy lever for the *strength* of
protection: it adds royalties but slows the spread.

    improved_seed -[+](1)-> breeder_income -[+](1)-> breeding_investment -[+](4)-> improved_seed
    seed_adoption -[+]-> breeder_income
    breeders_rights -[+]-> breeder_income,  breeders_rights -[-]-> seed_adoption
    food_price -[-]-> consumer_welfare,  premium_price -[-]-> consumer_welfare
    premium_supply -[+]-> consumer_welfare

The *duration* of exclusivity is modelled separately, as extra delay on
``improved_seed -> seed_adoption`` (see ``delay_report``): it lengthens the adopters'
window and postpones the consumers' gains and the fall in hunger. Rights hurt consumers
at once (t=0) and help them only once the reinvested royalties produce a better variety
(mixed from t=7). The new nodes change no baseline effects.

Passages, worths and delays are illustrative, not taken from a real corpus, so every
edge has ``origin="hypothesis"``. Worths are relative to an anchor link of worth 1
(proportional pass-through). Node kinds (``KINDS``) let solution patterns match: the
supply treadmill occurs three times (bulk grain to farmers and to adopters, premium
grain to adopters).

``pest_toy_graph()`` is a separate case, built so that each system archetype in the
pattern library matches once on direct links (delays in seasons, in brackets):

    pest_damage -[+]-> spraying -[-]-> pest_damage                   (balancing: the fix)
    spraying -[+](3)-> pest_resistance -[+]-> pest_damage            (fixes that fail)
    pest_damage -[+]-> ipm_adoption -[-](2)-> pest_damage            (the fundamental solution)
    spraying -[+]-> enemy_mortality -[-]-> ipm_adoption              (shifting the burden)
    pest_damage -[-]-> crop_yield
    crop_yield -[+]-> fertiliser_use -[+]-> crop_yield               (reinforcing growth)
    crop_yield -[+]-> nutrient_mining -[-](2)-> crop_yield           (limits to growth)

Spraying works at once but fails later: its effect on ``pest_damage`` is negative at
t=0 and mixed from t=2 (natural enemies lost, so integrated pest management, IPM, works
less) and t=3 (resistance). The archetypes overlap at spraying, so no single remedy
fixes it. It has six cycles, three of each polarity, and no treadmill (no price node).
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

_ACTOR_EDGES = [
    ("improved_seed", "breeder_income", 1, 1.0, 1,
     "Sales of seed to the first growers earned the breeder its first returns on the variety."),
    ("seed_adoption", "breeder_income", 1, 1.0, 0, "As the variety spread, more growers bought its seed from the breeder."),
    ("breeders_rights", "breeder_income", 1, 1.5, 0,
     "Protection let the breeder collect a royalty on every bag, farm-saved seed included."),
    ("breeders_rights", "seed_adoption", -1, 0.5, 0, "The royalty made seed dearer, and the variety spread more slowly."),
    ("breeder_income", "breeding_investment", 1, 1.0, 1, "Royalty income went back into the breeding programme."),
    ("breeding_investment", "improved_seed", 1, 0.5, 4,
     "Each new cycle of crosses took four seasons to deliver a better variety."),
    ("food_price", "consumer_welfare", -1, 1.0, 0,
     "When grain was dear, town households had less left for everything else."),
    ("premium_price", "consumer_welfare", -1, 0.5, 0, "As premium flour got cheaper, more households could afford it."),
    ("premium_supply", "consumer_welfare", 1, 0.5, 0,
     "With more of the better grain in the shops, better bread reached most tables."),
]

_PEST_EDGES = [
    ("pest_damage", "spraying", 1, 1.0, 0, "As the infestation worsened, farmers sprayed more often."),
    ("spraying", "pest_damage", -1, 2.0, 0, "Fields sprayed that week lost far fewer plants to the pest."),
    ("spraying", "pest_resistance", 1, 0.5, 3,
     "After three seasons of heavy spraying the pest no longer died at the usual dose."),
    ("pest_resistance", "pest_damage", 1, 1.0, 0, "Resistant populations stripped the crop despite treatment."),
    ("spraying", "enemy_mortality", 1, 1.0, 0, "The spray killed the wasps and beetles that prey on the pest."),
    ("enemy_mortality", "ipm_adoption", -1, 0.7, 0,
     "Without natural enemies in the fields, the integrated methods stopped working and farmers gave them up."),
    ("pest_damage", "ipm_adoption", 1, 0.5, 0, "Heavy losses drew farmers to the field schools on integrated pest management."),
    ("ipm_adoption", "pest_damage", -1, 1.0, 2,
     "Two seasons after the field schools, trained farmers' fields had much less damage."),
    ("pest_damage", "crop_yield", -1, 1.0, 0, "Where the pest spread, yields fell by a third."),
    ("crop_yield", "fertiliser_use", 1, 0.7, 0, "A good harvest left farmers cash for more fertiliser."),
    ("crop_yield", "nutrient_mining", 1, 1.0, 0, "Each bigger harvest carried more nutrients off the fields."),
    ("nutrient_mining", "crop_yield", -1, 0.7, 2,
     "Two seasons on, the depleted soils yielded less whatever was applied."),
]

# Node kinds, used by solution-pattern roles (signedgraph.patterns).
KINDS = {
    "rainfall": "environment", "flooding": "environment",
    "crop_yield": "supply", "premium_supply": "supply", "adopter_yield": "supply",
    "food_price": "price", "premium_price": "price", "adopter_price": "price",
    "farm_income": "income", "adopter_income": "income", "breeder_income": "income",
    "hunger": "welfare", "consumer_welfare": "welfare",
    "labour_productivity": "input", "fertiliser_use": "input",
    "improved_seed": "innovation", "seed_adoption": "adoption", "adopter_quality": "quality",
    "breeders_rights": "policy", "breeding_investment": "investment",
    "pest_damage": "damage", "pest_resistance": "biology", "enemy_mortality": "biology",
    "spraying": "practice", "ipm_adoption": "practice", "nutrient_mining": "soil",
}


def _build(edges: list[tuple[str, str, int, float, int, str]]) -> SignedGraph:
    ids = sorted({end for s, t, *_ in edges for end in (s, t)})
    return SignedGraph(
        nodes=tuple(Node(id=i, label=i.replace("_", " "), kind=KINDS.get(i)) for i in ids),
        edges=tuple(
            SignedEdge(source=s, target=t, sign=sign, worth=w, delay=d, passage=p, citation="toy corpus")
            for s, t, sign, w, d, p in edges
        ),
        time_unit=TIME_UNIT,
    )


def toy_graph() -> SignedGraph:
    return _build(_EDGES)


def seeded_toy_graph() -> SignedGraph:
    """``toy_graph()`` plus an improved seed, its early adopters, the breeder and consumers."""
    return _build(_EDGES + _SEED_EDGES + _ACTOR_EDGES)


def pest_toy_graph() -> SignedGraph:
    """Pests, spraying, IPM and soil fertility: one match of each system archetype."""
    # fertiliser_use -> crop_yield reuses the baseline passage.
    return _build(_PEST_EDGES + [e for e in _EDGES if e[:2] == ("fertiliser_use", "crop_yield")])
