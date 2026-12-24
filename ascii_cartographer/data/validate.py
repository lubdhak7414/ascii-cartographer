"""Map validators, the project's real metric.

Structural checks (dimensions, glyph whitelist, connectivity, singletons) work on a
raw grid; validate_example and the corpus CLI parse full training strings and add
the legend-consistency check.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import deque
from dataclasses import dataclass

from ascii_cartographer.glyphs import (
    ALL_GLYPHS,
    FLOOR_CLASS,
    GLYPH_NAMES,
    GRID_H,
    GRID_W,
    SINGLETON_GLYPHS,
)


@dataclass
class ValidationResult:
    """All check results for one map or training example."""

    errors: list[str]

    @property
    def ok(self) -> bool:
        return not self.errors

    @property
    def well_formed(self) -> bool:
        """Format, dimension, glyph, legend, singleton checks all passed."""
        return not any(
            e.startswith(("format:", "dimensions:", "glyph:", "legend:", "singleton:", "border:"))
            for e in self.errors
        )

    @property
    def connected(self) -> bool:
        """Connectivity, only meaningful once format and dimensions pass."""
        if any(e.startswith(("format:", "dimensions:")) for e in self.errors):
            return False
        return not any(e.startswith("connectivity:") for e in self.errors)


def check_dimensions(grid: list[str]) -> list[str]:
    errors = []
    if len(grid) != GRID_H:
        errors.append(f"dimensions: expected {GRID_H} rows, got {len(grid)}")
    for i, row in enumerate(grid):
        if len(row) != GRID_W:
            errors.append(f"dimensions: row {i} has {len(row)} cols, expected {GRID_W}")
    return errors


def check_glyph_whitelist(grid: list[str]) -> list[str]:
    errors = []
    bad = {ch for row in grid for ch in row} - ALL_GLYPHS
    if bad:
        errors.append(f"glyph: unknown glyphs {sorted(bad)!r} not in whitelist")
    return errors


def check_singletons(grid: list[str]) -> list[str]:
    errors = []
    for glyph in SINGLETON_GLYPHS:
        count = sum(row.count(glyph) for row in grid)
        if count > 1:
            errors.append(f"singleton: glyph {glyph!r} appears {count} times, expected <=1")
    return errors


def check_border_sanity(grid: list[str], wall_glyph: str = "#") -> list[str]:
    """Dungeon-class maps should be walled in: the outer ring is not floor-class."""
    errors = []
    top, bottom = grid[0], grid[-1]
    if any(ch in FLOOR_CLASS for ch in top) or any(ch in FLOOR_CLASS for ch in bottom):
        errors.append("border: top/bottom row leaks floor-class tiles past the wall")
    for row in grid:
        if row[0] in FLOOR_CLASS or row[-1] in FLOOR_CLASS:
            errors.append("border: left/right column leaks floor-class tiles past the wall")
            break
    return errors


def flood_fill_components(grid: list[str], glyph_class: frozenset[str]) -> list[set[tuple[int, int]]]:
    """4-connected components of cells whose glyph is in `glyph_class`."""
    h, w = len(grid), len(grid[0]) if grid else 0
    seen: set[tuple[int, int]] = set()
    components = []
    for r in range(h):
        for c in range(w):
            if grid[r][c] not in glyph_class or (r, c) in seen:
                continue
            component = set()
            queue = deque([(r, c)])
            seen.add((r, c))
            while queue:
                cr, cc = queue.popleft()
                component.add((cr, cc))
                for nr, nc in ((cr - 1, cc), (cr + 1, cc), (cr, cc - 1), (cr, cc + 1)):
                    if (
                        0 <= nr < h
                        and 0 <= nc < w
                        and grid[nr][nc] in glyph_class
                        and (nr, nc) not in seen
                    ):
                        seen.add((nr, nc))
                        queue.append((nr, nc))
            components.append(component)
    return components


def check_connectivity(grid: list[str]) -> list[str]:
    """All floor-class tiles must be one 4-connected blob (or there are none at all)."""
    components = flood_fill_components(grid, FLOOR_CLASS)
    if len(components) > 1:
        sizes = sorted((len(c) for c in components), reverse=True)
        return [
            f"connectivity: floor-class tiles form {len(components)} disconnected "
            f"components (sizes {sizes})"
        ]
    return []


def check_legend(grid: list[str], legend_pairs: dict[str, str]) -> list[str]:
    """Legend must list exactly the glyphs present in the grid, correctly named."""
    present = {ch for row in grid for ch in row}
    legend_glyphs = set(legend_pairs)
    errors = []
    missing = present - legend_glyphs
    extra = legend_glyphs - present
    if missing:
        errors.append(f"legend: missing entries for glyphs {sorted(missing)!r}")
    if extra:
        errors.append(f"legend: entries for glyphs not in grid {sorted(extra)!r}")
    wrong = {
        glyph: legend_pairs[glyph]
        for glyph in sorted(present & legend_glyphs)
        if glyph in GLYPH_NAMES and legend_pairs[glyph] != GLYPH_NAMES[glyph]
    }
    if wrong:
        errors.append(f"legend: wrong names {wrong!r}")
    return errors


def validate_grid(
    grid: list[str],
    legend_pairs: dict[str, str] | None = None,
    require_border: bool = False,
) -> ValidationResult:
    """Run all structural checks on a raw grid. Pass `legend_pairs` to also check the
    legend; pass `require_border` for dungeon-class maps that must be walled in."""
    errors: list[str] = []
    errors += check_dimensions(grid)
    if len(grid) != GRID_H or any(len(row) != GRID_W for row in grid):
        # Dimension mismatch makes every other positional check meaningless.
        return ValidationResult(errors)
    errors += check_glyph_whitelist(grid)
    errors += check_singletons(grid)
    errors += check_connectivity(grid)
    if require_border:
        errors += check_border_sanity(grid)
    if legend_pairs is not None:
        errors += check_legend(grid, legend_pairs)
    return ValidationResult(errors)


def parse_legend_line(legend_line: str) -> dict[str, str]:
    """Parse 'glyph=name glyph=name ...' into a dict. Tolerant of an empty line."""
    pairs: dict[str, str] = {}
    for token in legend_line.split():
        if "=" not in token:
            continue
        glyph, _, name = token.partition("=")
        pairs[glyph] = name
    return pairs


def parse_training_string(text: str) -> tuple[str, list[str], dict[str, str]]:
    """Split a full `<|prompt|> ... <|map|> ... <|legend|> ... <|end|>` string into
    (description, grid rows, legend pairs)."""
    if "<|map|>" not in text or "<|legend|>" not in text:
        raise ValueError("training string missing <|map|> or <|legend|> marker")
    prompt_part, rest = text.split("<|map|>", 1)
    description = prompt_part.split("<|prompt|>", 1)[-1].strip()
    map_part, legend_part = rest.split("<|legend|>", 1)
    legend_part = legend_part.split("<|end|>", 1)[0]
    grid = [row for row in map_part.split("\n") if row != ""]
    # the split above can leave a leading/trailing artifact from surrounding spaces;
    # strip exactly one leading space that separates "<|map|>" from the grid, and one
    # trailing space that separates the grid from "<|legend|>".
    if grid and grid[0].startswith(" "):
        grid[0] = grid[0][1:]
    if grid and grid[-1].endswith(" "):
        grid[-1] = grid[-1][:-1]
    return description, grid, parse_legend_line(legend_part.strip())


def validate_example(text: str, require_border: bool = False) -> ValidationResult:
    """Validate one full serialized training string."""
    try:
        _, grid, legend_pairs = parse_training_string(text)
    except ValueError as exc:
        return ValidationResult([f"format: {exc}"])
    return validate_grid(grid, legend_pairs=legend_pairs, require_border=require_border)


def validate_corpus_file(path: str) -> list[str]:
    """Validate every JSONL record in a corpus file. Returns a flat list of
    '<line_no>: <error>' strings; empty means everything passed."""
    all_errors = []
    with open(path, encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.rstrip("\n")
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                all_errors.append(f"{line_no}: invalid JSON ({exc})")
                continue
            text = record.get("text")
            if not isinstance(text, str):
                all_errors.append(f"{line_no}: record missing string 'text' field")
                continue
            result = validate_example(text)
            all_errors.extend(f"{line_no}: {e}" for e in result.errors)
    return all_errors


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", help="path to a JSONL corpus file")
    args = parser.parse_args()

    errors = validate_corpus_file(args.corpus)
    n_records = sum(1 for line in open(args.corpus, encoding="utf-8") if line.strip())
    if errors:
        print(f"FAIL: {len(errors)} error(s) across {n_records} records in {args.corpus}")
        for e in errors[:200]:
            print(f"  {e}")
        if len(errors) > 200:
            print(f"  ... and {len(errors) - 200} more")
        sys.exit(1)
    print(f"OK: {n_records} records in {args.corpus} all valid")


if __name__ == "__main__":
    main()
