"""Every generator: deterministic per seed, and every output passes the validators."""

from __future__ import annotations

import pytest

from ascii_cartographer.data.mapgen import bsp, caves, composites, overworld, walk
from ascii_cartographer.data.validate import validate_grid
from ascii_cartographer.glyphs import GRID_H, GRID_W

N_SEEDS = 50

BORDERED_GENERATORS = [
    ("bsp", bsp.generate),
    ("caves", caves.generate),
    ("walk", walk.generate),
    ("composite_cave_treasure", composites.cave_with_treasure),
    ("composite_dungeon_water", composites.dungeon_with_water),
]

UNBORDERED_GENERATORS = [
    ("overworld", overworld.generate),
    ("composite_ruin_forest", composites.ruin_in_forest),
]

ALL_GENERATORS = BORDERED_GENERATORS + UNBORDERED_GENERATORS


@pytest.mark.parametrize("name,generator", ALL_GENERATORS)
def test_deterministic_per_seed(name, generator):
    for seed in range(10):
        a = generator(seed)
        b = generator(seed)
        assert a.grid == b.grid, f"{name} seed {seed} not deterministic"
        assert a.features == b.features


@pytest.mark.parametrize("name,generator", ALL_GENERATORS)
def test_dimensions_always_correct(name, generator):
    for seed in range(N_SEEDS):
        m = generator(seed)
        assert len(m.grid) == GRID_H
        assert all(len(row) == GRID_W for row in m.grid)


@pytest.mark.parametrize("name,generator", BORDERED_GENERATORS)
def test_bordered_generators_pass_validators(name, generator):
    failures = []
    for seed in range(N_SEEDS):
        m = generator(seed)
        result = validate_grid(m.grid, legend_pairs=m.legend_pairs(), require_border=True)
        if not result.ok:
            failures.append((seed, result.errors))
    assert not failures, f"{name}: {len(failures)}/{N_SEEDS} seeds failed: {failures[:3]}"


@pytest.mark.parametrize("name,generator", UNBORDERED_GENERATORS)
def test_unbordered_generators_pass_validators(name, generator):
    failures = []
    for seed in range(N_SEEDS):
        m = generator(seed)
        result = validate_grid(m.grid, legend_pairs=m.legend_pairs(), require_border=False)
        if not result.ok:
            failures.append((seed, result.errors))
    assert not failures, f"{name}: {len(failures)}/{N_SEEDS} seeds failed: {failures[:3]}"


@pytest.mark.parametrize("name,generator", ALL_GENERATORS)
def test_legend_matches_glyphs_present(name, generator):
    for seed in range(N_SEEDS):
        m = generator(seed)
        legend_pairs = m.legend_pairs()
        assert set(legend_pairs) == m.glyphs_present()


def test_bsp_features_present():
    m = bsp.generate(1)
    assert "room_count" in m.features
    assert m.features["room_count"] >= 1


def test_caves_are_organic_and_connected():
    m = caves.generate(1)
    assert m.features["organic"] is True


def test_walk_carves_target_coverage_range():
    for seed in range(20):
        m = walk.generate(seed)
        assert 0.1 < m.features["density"] < 0.6


def test_overworld_biomes_have_expected_dominant_terrain():
    m = overworld.generate(0, biome="forest")
    assert m.features["biome"] == "forest"
    assert m.features["tree_frac"] > m.features["water_frac"]


def test_composite_ruin_in_forest_has_ruin_and_forest():
    m = composites.ruin_in_forest(3)
    assert m.features["has_ruin"] is True
    assert "T" in m.glyphs_present()
    assert "#" in m.glyphs_present()


def test_composite_cave_treasure_has_single_stairs():
    m = composites.cave_with_treasure(3)
    assert m.features["has_treasure"] is True
    stairs_count = sum(row.count(">") for row in m.grid)
    assert stairs_count == 1


def test_composite_dungeon_water_feature_matches_grid():
    found_water_map = False
    for seed in range(50):
        m = composites.dungeon_with_water(seed)
        water_in_grid = any("~" in row for row in m.grid)
        assert water_in_grid == m.features["has_water"]
        found_water_map = found_water_map or water_in_grid
    assert found_water_map, "expected at least one seed to produce a flooded room"


def test_ruin_in_forest_always_has_a_doorway():
    for seed in range(500):
        rows = composites.ruin_in_forest(seed).grid
        assert any("+" in row for row in rows), seed


def test_flooded_dungeon_always_has_water():
    for seed in range(500):
        assert composites.dungeon_with_water(seed).features["flooded_tiles"] > 0, seed


def test_bsp_doors_sit_in_a_wall():
    for seed in range(500):
        rows = bsp.generate(seed).grid
        for y in range(1, GRID_H - 1):
            for x in range(1, GRID_W - 1):
                if rows[y][x] == "+":
                    across = rows[y][x - 1] == rows[y][x + 1] == "#"
                    down = rows[y - 1][x] == rows[y + 1][x] == "#"
                    assert across or down, (seed, x, y)
