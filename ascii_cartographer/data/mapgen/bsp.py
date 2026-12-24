"""BSP room-and-corridor dungeons (classic RogueBasin recipe).

Recursively split a rectangle horizontally or vertically at a random ratio, place a
room inside each leaf, then connect sibling leaves with L-shaped corridors while
walking back up the split tree. Doors are dropped wherever a corridor meets a room's
wall ring.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from ascii_cartographer.glyphs import DOOR, FLOOR, GRID_H, GRID_W, STAIRS, START, WALL, GeneratedMap

MIN_LEAF_W = 6
MIN_LEAF_H = 5
SPLIT_RATIO_RANGE = (0.3, 0.7)


@dataclass
class Rect:
    x: int
    y: int
    w: int
    h: int

    @property
    def center(self) -> tuple[int, int]:
        return self.x + self.w // 2, self.y + self.h // 2


class BSPNode:
    """One node of the split tree. Leaves carry a placed room rect."""

    def __init__(self, rect: Rect):
        self.rect = rect
        self.left: BSPNode | None = None
        self.right: BSPNode | None = None
        self.room: Rect | None = None

    def is_leaf(self) -> bool:
        return self.left is None and self.right is None


def _build_tree(rect: Rect, rng: random.Random, depth: int, max_depth: int) -> BSPNode:
    node = BSPNode(rect)
    can_split_h = rect.h >= 2 * MIN_LEAF_H  # cut across height (top/bottom)
    can_split_v = rect.w >= 2 * MIN_LEAF_W  # cut across width (left/right)
    if depth >= max_depth or not (can_split_h or can_split_v):
        return node

    if can_split_h and can_split_v:
        split_horiz = rng.random() < 0.5
    else:
        split_horiz = can_split_h
    ratio = rng.uniform(*SPLIT_RATIO_RANGE)
    if split_horiz:
        cut = rect.y + max(MIN_LEAF_H, min(rect.h - MIN_LEAF_H, round(rect.h * ratio)))
        top = Rect(rect.x, rect.y, rect.w, cut - rect.y)
        bottom = Rect(rect.x, cut, rect.w, rect.y + rect.h - cut)
        node.left = _build_tree(top, rng, depth + 1, max_depth)
        node.right = _build_tree(bottom, rng, depth + 1, max_depth)
    else:
        cut = rect.x + max(MIN_LEAF_W, min(rect.w - MIN_LEAF_W, round(rect.w * ratio)))
        left = Rect(rect.x, rect.y, cut - rect.x, rect.h)
        right = Rect(cut, rect.y, rect.x + rect.w - cut, rect.h)
        node.left = _build_tree(left, rng, depth + 1, max_depth)
        node.right = _build_tree(right, rng, depth + 1, max_depth)
    return node


def _place_rooms(node: BSPNode, rng: random.Random) -> None:
    if node.is_leaf():
        rect = node.rect
        margin = 1
        max_w = max(3, rect.w - 2 * margin)
        max_h = max(3, rect.h - 2 * margin)
        w = rng.randint(min(3, max_w), max_w)
        h = rng.randint(min(3, max_h), max_h)
        x = rect.x + margin + rng.randint(0, max(0, rect.w - 2 * margin - w))
        y = rect.y + margin + rng.randint(0, max(0, rect.h - 2 * margin - h))
        node.room = Rect(x, y, w, h)
        return
    _place_rooms(node.left, rng)
    _place_rooms(node.right, rng)


def _carve_room(grid: list[list[str]], room: Rect) -> None:
    for ry in range(room.y, room.y + room.h):
        for rx in range(room.x, room.x + room.w):
            grid[ry][rx] = FLOOR


def _carve_corridor(
    grid: list[list[str]], a: tuple[int, int], b: tuple[int, int], rng: random.Random
) -> None:
    (ax, ay), (bx, by) = a, b
    corners = [(bx, ay), (ax, by)]
    cx, cy = rng.choice(corners)
    for x in range(min(ax, cx), max(ax, cx) + 1):
        if grid[ay][x] == WALL:
            grid[ay][x] = FLOOR
    for y in range(min(ay, cy), max(ay, cy) + 1):
        if grid[y][cx] == WALL:
            grid[y][cx] = FLOOR
    for x in range(min(cx, bx), max(cx, bx) + 1):
        if grid[by][x] == WALL:
            grid[by][x] = FLOOR
    for y in range(min(cy, by), max(cy, by) + 1):
        if grid[y][bx] == WALL:
            grid[y][bx] = FLOOR


def _connect(node: BSPNode, grid: list[list[str]], rng: random.Random) -> tuple[int, int]:
    if node.is_leaf():
        return node.room.center
    left_center = _connect(node.left, grid, rng)
    right_center = _connect(node.right, grid, rng)
    _carve_corridor(grid, left_center, right_center, rng)
    return rng.choice([left_center, right_center])


def _collect_rooms(node: BSPNode, rooms: list[Rect]) -> None:
    if node.is_leaf():
        rooms.append(node.room)
        return
    _collect_rooms(node.left, rooms)
    _collect_rooms(node.right, rooms)


def _drop_doors(grid: list[list[str]], rooms: list[Rect]) -> int:
    """Wherever a corridor crosses a room's wall ring (wall on both sides of the
    cell), turn that cell into a door. A corridor running along the wall gets none.
    Returns the number of doors placed."""
    door_count = 0
    for room in rooms:
        # (x, y, dx, dy): a ring cell and the direction its wall runs; no corners
        ring = []
        for x in range(room.x, room.x + room.w):
            ring.append((x, room.y - 1, 1, 0))
            ring.append((x, room.y + room.h, 1, 0))
        for y in range(room.y, room.y + room.h):
            ring.append((room.x - 1, y, 0, 1))
            ring.append((room.x + room.w, y, 0, 1))
        for x, y, dx, dy in ring:
            if (
                grid[y][x] == FLOOR
                and grid[y - dy][x - dx] == WALL
                and grid[y + dy][x + dx] == WALL
            ):
                grid[y][x] = DOOR
                door_count += 1
    return door_count


def _bfs_farthest(grid: list[list[str]], start: tuple[int, int]) -> tuple[int, int]:
    from collections import deque

    from ascii_cartographer.glyphs import FLOOR_CLASS

    h, w = len(grid), len(grid[0])
    seen = {start}
    queue = deque([start])
    farthest = start
    while queue:
        x, y = queue.popleft()
        farthest = (x, y)
        for nx, ny in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
            if 0 <= nx < w and 0 <= ny < h and (nx, ny) not in seen and grid[ny][nx] in FLOOR_CLASS:
                seen.add((nx, ny))
                queue.append((nx, ny))
    return farthest


def generate(seed: int, max_depth: int | None = None) -> GeneratedMap:
    """Generate one BSP dungeon deterministically from `seed`."""
    rng = random.Random(seed)
    if max_depth is None:
        max_depth = rng.randint(2, 3)

    grid = [[WALL for _ in range(GRID_W)] for _ in range(GRID_H)]
    root_rect = Rect(1, 1, GRID_W - 2, GRID_H - 2)
    tree = _build_tree(root_rect, rng, depth=0, max_depth=max_depth)
    _place_rooms(tree, rng)

    rooms: list[Rect] = []
    _collect_rooms(tree, rooms)
    for room in rooms:
        _carve_room(grid, room)
    _connect(tree, grid, rng)
    door_count = _drop_doors(grid, rooms)

    rooms_sorted = sorted(rooms, key=lambda r: (r.y, r.x))
    start_room = rooms_sorted[0]
    start_pos = start_room.center
    grid[start_pos[1]][start_pos[0]] = START
    stairs_pos = _bfs_farthest(grid, start_pos)
    if stairs_pos != start_pos:
        grid[stairs_pos[1]][stairs_pos[0]] = STAIRS

    grid_rows = ["".join(row) for row in grid]
    from ascii_cartographer.glyphs import floor_fraction

    features = {
        "room_count": len(rooms),
        "door_count": door_count,
        "has_stairs": stairs_pos != start_pos,
        "density": round(floor_fraction(grid_rows), 3),
        "cramped": len(rooms) <= 3,
    }
    return GeneratedMap(grid=grid_rows, kind="bsp", seed=seed, features=features)
