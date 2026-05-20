"""GeneratedMap features in, honest ground-truth description out.

Seeded template banks per generator kind, filled only with facts the features dict
proves. Multiple templates keep the model from shortcutting on exact wording.
"""

from __future__ import annotations

import random

from ascii_cartographer.glyphs import GeneratedMap

_SIZE_WORDS_ROOMS = [
    (0, 3, "cramped"),
    (3, 5, "modest"),
    (5, 8, "sprawling"),
    (8, 999, "vast"),
]


def _size_word(room_count: int) -> str:
    for low, high, word in _SIZE_WORDS_ROOMS:
        if low <= room_count < high:
            return word
    return "modest"


def _density_word(density: float) -> str:
    if density < 0.2:
        return "tight"
    if density < 0.35:
        return "moderate"
    return "open"


def _article(word: str) -> str:
    return "an" if word[:1].lower() in "aeiou" else "a"


BSP_TEMPLATES = [
    "a {size} {room_count}-room dungeon{door_clause}{stairs_clause}",
    "a stone dungeon of {room_count} rooms linked by corridors{door_clause}{stairs_clause}",
    "a {size} dungeon complex with {room_count} chambers{door_clause}{stairs_clause}",
    "{room_count} interconnected rooms carved from stone, {density_word} in layout{door_clause}{stairs_clause}",
]

CAVES_TEMPLATES = [
    "a winding natural cave with {density_word} floor space{stairs_clause}",
    "an organic cavern, its walls curling around {article} {density_word} chamber{stairs_clause}",
    "a rough-hewn cave system with irregular walls{stairs_clause}",
    "{article} {density_word} cave, floor and rock blending in uneven curves{stairs_clause}",
]

WALK_TEMPLATES = [
    "a narrow winding tunnel carved through rock{stairs_clause}",
    "a meandering underground passage, twisting back on itself{stairs_clause}",
    "a snaking corridor dug by some tireless burrower{stairs_clause}",
    "{article} {density_word} maze of tunnels wandering without a clear plan{stairs_clause}",
]

BIOME_TEMPLATES = {
    "plains": [
        "an open grassy plain{tree_clause}{water_clause}{mountain_clause}",
        "a wide grass field{tree_clause}{water_clause}{mountain_clause}",
    ],
    "forest": [
        "a dense forest{water_clause}{mountain_clause}, grass peeking through the trees",
        "a thick woodland{water_clause}{mountain_clause}",
        "a tree-choked grove{water_clause}{mountain_clause}",
    ],
    "wetland": [
        "a marshy wetland{tree_clause}{mountain_clause}, water pooling across the ground",
        "a waterlogged lowland{tree_clause}{mountain_clause}",
    ],
    "highland": [
        "a rocky highland{tree_clause}{water_clause}, mountains breaking up the terrain",
        "a mountainous stretch of terrain{tree_clause}{water_clause}",
    ],
}

RUIN_FOREST_TEMPLATES = [
    "a small stone ruin hidden in a dense forest",
    "a crumbling ruin swallowed by the surrounding woods",
    "an overgrown ruin buried deep in a forest grove",
    "a forgotten stone ruin hidden within the woods",
]

CAVE_TREASURE_TEMPLATES = [
    "a natural cave with a treasure chamber deep at its farthest end",
    "a cavern whose innermost room holds hidden treasure",
    "a winding cave leading to a secluded treasure room",
    "{article} {density_word} cave system guarding treasure in its deepest chamber",
]

DUNGEON_WATER_TEMPLATES = [
    "a stone dungeon with a flooded chamber among its rooms",
    "a {room_count}-room dungeon, one room partly flooded with water",
    "a dungeon complex with a shallow water pool in one of its rooms",
    "a dungeon of stone corridors, water seeping into a chamber",
]


def _door_clause(features: dict) -> str:
    doors = features.get("door_count", 0)
    if doors <= 0:
        return ""
    if doors == 1:
        return ", a single door guarding the way"
    return f", {doors} doors linking its rooms"


def _stairs_clause(features: dict) -> str:
    return " with stairs down" if features.get("has_stairs") else ""


def _tree_clause(features: dict) -> str:
    frac = features.get("tree_frac", 0.0)
    if frac > 0.15:
        return ", scattered trees breaking up the ground"
    return ""


def _water_clause(features: dict) -> str:
    frac = features.get("water_frac", 0.0)
    if frac > 0.1:
        return ", a pool of water nearby"
    return ""


def _mountain_clause(features: dict) -> str:
    frac = features.get("mountain_frac", 0.0)
    if frac > 0.1:
        return ", mountains rising in the distance"
    return ""


def _fill(template: str, features: dict) -> str:
    return template.format(
        size=_size_word(features.get("room_count", 0)),
        room_count=features.get("room_count", 0),
        density_word=_density_word(features.get("density", 0.0)),
        door_clause=_door_clause(features),
        stairs_clause=_stairs_clause(features),
        article=_article(_density_word(features.get("density", 0.0))),
        tree_clause=_tree_clause(features),
        water_clause=_water_clause(features),
        mountain_clause=_mountain_clause(features),
    )


def describe(generated_map: GeneratedMap) -> str:
    """Pick a template (seeded by the map's own seed, offset so it differs from
    generation-time random draws) and fill it in from `generated_map.features`."""
    rng = random.Random(generated_map.seed * 2654435761 + 1)
    kind = generated_map.kind
    features = generated_map.features

    if kind == "bsp":
        template = rng.choice(BSP_TEMPLATES)
    elif kind == "caves":
        template = rng.choice(CAVES_TEMPLATES)
    elif kind == "walk":
        template = rng.choice(WALK_TEMPLATES)
    elif kind == "overworld":
        biome = features.get("biome", "plains")
        template = rng.choice(BIOME_TEMPLATES[biome])
    elif kind == "composite_ruin_forest":
        template = rng.choice(RUIN_FOREST_TEMPLATES)
    elif kind == "composite_cave_treasure":
        template = rng.choice(CAVE_TREASURE_TEMPLATES)
    elif kind == "composite_dungeon_water":
        template = rng.choice(DUNGEON_WATER_TEMPLATES)
    else:
        raise ValueError(f"no description templates registered for map kind {kind!r}")

    text = _fill(template, features)
    # collapse the occasional double space left by an empty clause
    return " ".join(text.split())
