"""Corpus CLI: (description, map, legend) records as JSONL.

Mixes generators by weight, validates every map before writing, retries with the
next seed on failure. A reject-rate spike means a generator regressed.
"""

from __future__ import annotations

import argparse
import json
import os
import random
from dataclasses import dataclass
from typing import Callable

from ascii_cartographer.data.describe import describe
from ascii_cartographer.data.mapgen import bsp, caves, composites, overworld, walk
from ascii_cartographer.data.validate import validate_grid
from ascii_cartographer.glyphs import GeneratedMap

# walled in by construction, must show a solid border
_BORDERED_KINDS = {"bsp", "caves", "walk", "composite_cave_treasure", "composite_dungeon_water"}

# (kind, generator, mix weight); weights are normalized
GENERATORS: list[tuple[str, Callable[[int], GeneratedMap], float]] = [
    ("bsp", bsp.generate, 2.0),
    ("caves", caves.generate, 2.0),
    ("walk", walk.generate, 1.0),
    ("overworld", overworld.generate, 2.0),
    ("composite_ruin_forest", composites.ruin_in_forest, 1.0),
    ("composite_cave_treasure", composites.cave_with_treasure, 1.0),
    ("composite_dungeon_water", composites.dungeon_with_water, 1.0),
]


def make_training_string(description: str, generated_map: GeneratedMap) -> str:
    """`<|prompt|> {description} <|map|> {grid} <|legend|> {pairs} <|end|>`"""
    return (
        f"<|prompt|> {description} <|map|> {generated_map.to_text()} "
        f"<|legend|> {generated_map.legend_line()} <|end|>"
    )


def flip_horizontal(generated_map: GeneratedMap) -> GeneratedMap:
    """Mirror the grid left-right. Caller is responsible for using a direction-free
    description with a flipped map (mirroring doesn't change room counts, door counts,
    densities, biomes etc., so the same feature dict/description remains true)."""
    flipped_grid = [row[::-1] for row in generated_map.grid]
    return GeneratedMap(
        grid=flipped_grid,
        kind=generated_map.kind,
        seed=generated_map.seed,
        features=dict(generated_map.features),
    )


@dataclass
class GenerationReport:
    written: int
    rejected: int
    attempts: int
    by_kind: dict[str, int]


def _pick_kind(rng: random.Random) -> tuple[str, Callable[[int], GeneratedMap]]:
    total = sum(w for _, _, w in GENERATORS)
    pick = rng.uniform(0, total)
    upto = 0.0
    for name, fn, weight in GENERATORS:
        upto += weight
        if pick <= upto:
            return name, fn
    return GENERATORS[-1][0], GENERATORS[-1][1]


def generate_corpus(
    n: int,
    out_path: str,
    seed: int,
    block_size: int = 512,
    flip_augment: bool = False,
    max_attempts_per_example: int = 200,
) -> GenerationReport:
    """Write `n` valid (description, map, legend) training records to `out_path` as
    JSONL. Regenerates with the next seed on a validator failure or an over-length
    encoded example, up to `max_attempts_per_example` tries per slot."""
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    rng = random.Random(seed)
    written = 0
    rejected = 0
    attempts = 0
    by_kind: dict[str, int] = {}

    with open(out_path, "w", encoding="utf-8") as f:
        while written < n:
            kind_name, generator_fn = _pick_kind(rng)
            map_seed = rng.randrange(2**31)
            attempts += 1
            generated_map = generator_fn(map_seed)
            description = describe(generated_map)

            candidates = [generated_map]
            if flip_augment and rng.random() < 0.5:
                candidates.append(flip_horizontal(generated_map))

            wrote_one = False
            for candidate in candidates:
                if written >= n:
                    break
                result = validate_grid(
                    candidate.grid,
                    legend_pairs=candidate.legend_pairs(),
                    require_border=candidate.kind in _BORDERED_KINDS,
                )
                if not result.ok:
                    rejected += 1
                    continue
                text = make_training_string(description, candidate)
                # rough length guard: char count is an upper bound on token count for a
                # char-level vocab plus a handful of atomic specials, comfortably under
                # block_size for descriptions kept this short.
                if len(text) > block_size * 4:
                    rejected += 1
                    continue
                f.write(json.dumps({"text": text}) + "\n")
                written += 1
                by_kind[kind_name] = by_kind.get(kind_name, 0) + 1
                wrote_one = True

            if not wrote_one and not candidates:
                rejected += 1

            if attempts > n * max_attempts_per_example:
                raise RuntimeError(
                    f"generated only {written}/{n} valid maps after {attempts} attempts; "
                    "a generator or composite is producing mostly-invalid output"
                )

    return GenerationReport(written=written, rejected=rejected, attempts=attempts, by_kind=by_kind)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=1000, help="number of maps to generate")
    parser.add_argument("--out", default="data/corpus.txt", help="output JSONL path")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--block-size", type=int, default=512)
    parser.add_argument(
        "--flip-augment", action="store_true",
        help="also emit a horizontally-mirrored variant for some maps",
    )
    args = parser.parse_args()

    report = generate_corpus(
        n=args.n,
        out_path=args.out,
        seed=args.seed,
        block_size=args.block_size,
        flip_augment=args.flip_augment,
    )
    reject_rate = report.rejected / max(1, report.attempts)
    print(f"wrote {report.written} records to {args.out}")
    print(f"attempts={report.attempts} rejected={report.rejected} reject_rate={reject_rate:.2%}")
    print("by kind: " + ", ".join(f"{k}={v}" for k, v in sorted(report.by_kind.items())))


if __name__ == "__main__":
    main()
