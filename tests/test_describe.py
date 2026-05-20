"""The describer must only claim what the features dict proves."""

from __future__ import annotations

from ascii_cartographer.data.describe import describe
from ascii_cartographer.data.mapgen import bsp, caves, composites, overworld, walk


def test_bsp_room_count_appears_or_is_consistent():
    for seed in range(20):
        m = bsp.generate(seed)
        text = describe(m)
        if m.features["has_stairs"]:
            assert "stairs" in text
        else:
            assert "stairs" not in text


def test_bsp_door_claim_matches_feature():
    for seed in range(20):
        m = bsp.generate(seed)
        text = describe(m)
        if m.features["door_count"] > 0:
            assert "door" in text
        else:
            assert "door" not in text


def test_overworld_biome_words_match_dominant_terrain():
    m = overworld.generate(0, biome="forest")
    text = describe(m)
    assert "forest" in text or "wood" in text or "grove" in text

    m = overworld.generate(0, biome="wetland")
    text = describe(m)
    assert "marsh" in text or "waterlogged" in text or "wetland" in text


def test_overworld_never_claims_absent_terrain():
    for seed in range(30):
        m = overworld.generate(seed)
        text = describe(m)
        if m.features["water_frac"] <= 0.1:
            assert "water" not in text and "pool" not in text
        if m.features["mountain_frac"] <= 0.1:
            assert "mountain" not in text


def test_caves_description_never_mentions_rooms_or_doors():
    for seed in range(20):
        m = caves.generate(seed)
        text = describe(m)
        assert "room" not in text
        assert "door" not in text


def test_walk_description_is_tunnel_flavored():
    for seed in range(10):
        m = walk.generate(seed)
        text = describe(m)
        assert any(word in text for word in ("tunnel", "passage", "corridor", "maze"))


def test_composite_ruin_forest_mentions_ruin_and_forest():
    for seed in range(10):
        m = composites.ruin_in_forest(seed)
        text = describe(m)
        assert "ruin" in text
        assert "forest" in text or "wood" in text


def test_composite_cave_treasure_mentions_treasure():
    for seed in range(10):
        m = composites.cave_with_treasure(seed)
        text = describe(m)
        assert "treasure" in text


def test_composite_dungeon_water_mentions_water():
    for seed in range(10):
        m = composites.dungeon_with_water(seed)
        text = describe(m)
        assert "flood" in text or "water" in text


def test_description_is_deterministic_per_seed():
    m1 = bsp.generate(42)
    m2 = bsp.generate(42)
    assert describe(m1) == describe(m2)
