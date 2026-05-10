"""Fixed glyph set and grid size, defined once, imported everywhere.

Canvas is always 24x12. Adding a glyph means editing this module and nowhere else.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

GRID_W = 24
GRID_H = 12

WALL = "#"
FLOOR = "."
DOOR = "+"
STAIRS = ">"
WATER = "~"
TREE = "T"
MOUNTAIN = "^"
START = "@"

# walkable tiles; connectivity means every one reachable via 4-adjacency
FLOOR_CLASS = frozenset({FLOOR, DOOR, STAIRS, START})

WALL_CLASS = frozenset({WALL, WATER, TREE, MOUNTAIN})

ALL_GLYPHS = FLOOR_CLASS | WALL_CLASS

# names for legend lines ("glyph=name")
GLYPH_NAMES: dict[str, str] = {
    WALL: "wall",
    FLOOR: "floor",
    DOOR: "door",
    STAIRS: "stairs",
    WATER: "water",
    TREE: "tree",
    MOUNTAIN: "mountain",
    START: "start",
}

# at most one per map
SINGLETON_GLYPHS = frozenset({START, STAIRS})


@dataclass
class GeneratedMap:
    """Generator output: the grid plus proven facts the describer may claim.

    features holds only facts the generator can prove (room counts, water fraction);
    describe.py never invents a claim without a backing key here.
    """

    grid: list[str]
    kind: str
    seed: int
    features: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if len(self.grid) != GRID_H:
            raise ValueError(f"grid has {len(self.grid)} rows, expected {GRID_H}")
        for i, row in enumerate(self.grid):
            if len(row) != GRID_W:
                raise ValueError(f"row {i} has {len(row)} cols, expected {GRID_W}")

    def glyphs_present(self) -> set[str]:
        """Distinct glyphs actually used in the grid (for legend + validation)."""
        return {ch for row in self.grid for ch in row}

    def legend_pairs(self) -> dict[str, str]:
        """glyph -> name, only for glyphs actually present, in a stable display order."""
        present = self.glyphs_present()
        return {g: GLYPH_NAMES[g] for g in GLYPH_NAMES if g in present}

    def legend_line(self) -> str:
        return " ".join(f"{glyph}={name}" for glyph, name in self.legend_pairs().items())

    def to_text(self) -> str:
        return "\n".join(self.grid)


def count_glyph(grid: list[str], glyph: str) -> int:
    return sum(row.count(glyph) for row in grid)


def floor_fraction(grid: list[str]) -> float:
    total = GRID_W * GRID_H
    floor_tiles = sum(1 for row in grid for ch in row if ch in FLOOR_CLASS)
    return floor_tiles / total
