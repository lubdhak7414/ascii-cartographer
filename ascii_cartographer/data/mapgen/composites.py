"""Composite scenes: one generator's output layered on another's.

Dropping a walled room or water pool on a connected map can sever it, so every
composite ends with _keep_largest_floor_component and re-places the singleton
glyphs, staying connected by construction.
"""

from __future__ import annotations

import random
from collections import deque

from ascii_cartographer.data.mapgen import bsp, caves, overworld
from ascii_cartographer.glyphs import (
    DOOR,
    FLOOR,
    FLOOR_CLASS,
    GRID_H,
    GRID_W,
    STAIRS,
    START,
    TREE,
    WALL,
    WATER,
    GeneratedMap,
    floor_fraction,
)


def _floor_components(grid: list[list[str]]) -> list[set[tuple[int, int]]]:
    h, w = len(grid), len(grid[0])
    seen: set[tuple[int, int]] = set()
    components = []
    for y in range(h):
        for x in range(w):
            if grid[y][x] not in FLOOR_CLASS or (x, y) in seen:
                continue
            component = set()
            queue = deque([(x, y)])
            seen.add((x, y))
            while queue:
                cx, cy = queue.popleft()
                component.add((cx, cy))
                for nx, ny in ((cx + 1, cy), (cx - 1, cy), (cx, cy + 1), (cx, cy - 1)):
                    if (
                        0 <= nx < w
                        and 0 <= ny < h
                        and grid[ny][nx] in FLOOR_CLASS
                        and (nx, ny) not in seen
                    ):
                        seen.add((nx, ny))
                        queue.append((nx, ny))
            components.append(component)
    return components


def _keep_largest_floor_component(grid: list[list[str]], fallback_glyph: str) -> None:
    """Mutate `grid` in place: keep only the largest floor-class blob, paint every
    other floor-class tile over with `fallback_glyph`, and make sure a single `@`
    start survives somewhere inside what remains."""
    components = _floor_components(grid)
    if not components:
        return
    largest = max(components, key=len)
    for component in components:
        if component is largest:
            continue
        for x, y in component:
            grid[y][x] = fallback_glyph

    h, w = len(grid), len(grid[0])
    has_start = any(grid[y][x] == START for y in range(h) for x in range(w))
    if not has_start:
        # prefer relocating onto a plain floor tile rather than clobbering a door/stairs
        candidates = [p for p in largest if grid[p[1]][p[0]] == FLOOR] or list(largest)
        sx, sy = min(candidates, key=lambda p: (p[1], p[0]))
        grid[sy][sx] = START


def _bfs_distances(grid: list[str], start: tuple[int, int]) -> dict[tuple[int, int], int]:
    dist = {start: 0}
    queue = deque([start])
    while queue:
        x, y = queue.popleft()
        for nx, ny in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
            if (
                0 <= nx < GRID_W
                and 0 <= ny < GRID_H
                and grid[ny][nx] in FLOOR_CLASS
                and (nx, ny) not in dist
            ):
                dist[(nx, ny)] = dist[(x, y)] + 1
                queue.append((nx, ny))
    return dist


def _carve_path_to_main_area(
    grid: list[list[str]], start: tuple[int, int], ruin: set[tuple[int, int]]
) -> None:
    """Turn the shortest route from `start` to the largest open area outside `ruin`
    into floor, so a doorway facing trees does not leave the ruin cut off."""
    outside = [c for c in _floor_components(grid) if not c & ruin]
    if not outside:
        return
    main = max(outside, key=len)
    previous: dict[tuple[int, int], tuple[int, int] | None] = {start: None}
    queue = deque([start])
    while queue:
        cell = queue.popleft()
        if cell in main:
            while cell is not None:
                if grid[cell[1]][cell[0]] not in FLOOR_CLASS:
                    grid[cell[1]][cell[0]] = FLOOR
                cell = previous[cell]
            return
        x, y = cell
        for nxt in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
            if 0 <= nxt[0] < GRID_W and 0 <= nxt[1] < GRID_H and nxt not in ruin and nxt not in previous:
                previous[nxt] = cell
                queue.append(nxt)


def ruin_in_forest(seed: int) -> GeneratedMap:
    """A small walled ruin room dropped into a forest-biome overworld patch.

    The ruin's floor connects to the surrounding grass through a single doorway gap in
    its wall ring, with a path cleared through the trees if needed.
    `_keep_largest_floor_component` cleans up the rare case where the new wall ring
    happens to sever the forest's grass path.
    """
    rng = random.Random(seed)
    base = overworld.generate(seed, biome="forest")
    grid = [list(row) for row in base.grid]

    room_w = rng.randint(5, 8)
    room_h = rng.randint(4, 6)
    room_x = rng.randint(2, GRID_W - room_w - 2)
    room_y = rng.randint(2, GRID_H - room_h - 2)

    for x in range(room_x - 1, room_x + room_w + 1):
        grid[room_y - 1][x] = WALL
        grid[room_y + room_h][x] = WALL
    for y in range(room_y - 1, room_y + room_h + 1):
        grid[y][room_x - 1] = WALL
        grid[y][room_x + room_w] = WALL
    for y in range(room_y, room_y + room_h):
        for x in range(room_x, room_x + room_w):
            grid[y][x] = FLOOR

    side = rng.choice(["top", "bottom", "left", "right"])
    if side in ("top", "bottom"):
        gap_x = rng.randint(room_x, room_x + room_w - 1)
        gap_y = room_y - 1 if side == "top" else room_y + room_h
    else:
        gap_y = rng.randint(room_y, room_y + room_h - 1)
        gap_x = room_x - 1 if side == "left" else room_x + room_w
    grid[gap_y][gap_x] = DOOR

    step_x, step_y = {"top": (0, -1), "bottom": (0, 1), "left": (-1, 0), "right": (1, 0)}[side]
    ruin = {
        (x, y)
        for x in range(room_x - 1, room_x + room_w + 1)
        for y in range(room_y - 1, room_y + room_h + 1)
    }
    _carve_path_to_main_area(grid, (gap_x + step_x, gap_y + step_y), ruin)

    _keep_largest_floor_component(grid, fallback_glyph=TREE)

    grid_rows = ["".join(row) for row in grid]
    features = {
        "biome": "forest",
        "has_ruin": True,
        "door_count": 1,
        "density": round(floor_fraction(grid_rows), 3),
        "tree_frac": round(sum(row.count(TREE) for row in grid_rows) / (GRID_W * GRID_H), 3),
    }
    return GeneratedMap(grid=grid_rows, kind="composite_ruin_forest", seed=seed, features=features)


def cave_with_treasure(seed: int) -> GeneratedMap:
    """CA cave whose BFS-farthest chamber doubles as the treasure room.

    caves.generate already puts stairs at the farthest floor tile; this relabels
    that fact for the describer instead of placing a second stairs glyph.
    """
    base = caves.generate(seed)
    start_pos = next(
        (x, y) for y in range(GRID_H) for x in range(GRID_W) if base.grid[y][x] == START
    )
    dist = _bfs_distances(base.grid, start_pos)
    treasure_pos = max(dist, key=dist.get) if dist else start_pos

    features = dict(base.features)
    features["has_treasure"] = True
    features["treasure_distance"] = dist.get(treasure_pos, 0)
    return GeneratedMap(grid=list(base.grid), kind="composite_cave_treasure", seed=seed, features=features)


def dungeon_with_water(seed: int) -> GeneratedMap:
    """A BSP dungeon with a shallow water pool flooding part of one room.

    The pool is checkerboarded so a floor lattice usually survives through it;
    `_keep_largest_floor_component` handles the rare case where it doesn't.
    """
    rng = random.Random(seed)
    base = bsp.generate(seed)
    grid = [list(row) for row in base.grid]

    floor_cells = [(x, y) for y in range(GRID_H) for x in range(GRID_W) if grid[y][x] == FLOOR]
    flooded = 0
    # only even-parity cells flood, so centre the pool on one to guarantee water
    centres = [(x, y) for x, y in floor_cells if (x + y) % 2 == 0]
    if centres:
        cx, cy = rng.choice(centres)
        pool_w = rng.randint(2, 3)
        pool_h = rng.randint(2, 3)
        for y in range(max(1, cy - pool_h // 2), min(GRID_H - 1, cy + pool_h // 2 + 1)):
            for x in range(max(1, cx - pool_w // 2), min(GRID_W - 1, cx + pool_w // 2 + 1)):
                if grid[y][x] == FLOOR and (x + y) % 2 == 0:
                    grid[y][x] = WATER
                    flooded += 1

    _keep_largest_floor_component(grid, fallback_glyph=WALL)

    # a stairs glyph may have been painted over by the fallback; re-place it if so
    if not any(grid[y][x] == STAIRS for y in range(GRID_H) for x in range(GRID_W)):
        start_pos = next(
            (x, y) for y in range(GRID_H) for x in range(GRID_W) if grid[y][x] == START
        )
        dist = _bfs_distances(["".join(row) for row in grid], start_pos)
        if dist:
            fx, fy = max(dist, key=dist.get)
            if (fx, fy) != start_pos:
                grid[fy][fx] = STAIRS

    grid_rows = ["".join(row) for row in grid]
    features = dict(base.features)
    features["has_water"] = flooded > 0
    features["flooded_tiles"] = flooded
    features["density"] = round(floor_fraction(grid_rows), 3)
    features["has_stairs"] = any(STAIRS in row for row in grid_rows)
    return GeneratedMap(grid=grid_rows, kind="composite_dungeon_water", seed=seed, features=features)
