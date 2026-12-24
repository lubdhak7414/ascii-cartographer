"""Validators must catch every deliberately-broken map: wrong dims, bad glyph, legend
mismatch, disconnected floor, singleton violations."""

from __future__ import annotations

import json

from ascii_cartographer.data.validate import (
    check_connectivity,
    check_dimensions,
    check_glyph_whitelist,
    check_legend,
    check_singletons,
    parse_training_string,
    validate_corpus_file,
    validate_example,
    validate_grid,
)
from ascii_cartographer.glyphs import GRID_H, GRID_W

GOOD_GRID = ["#" * GRID_W] + ["#" + "." * (GRID_W - 2) + "#" for _ in range(GRID_H - 2)] + ["#" * GRID_W]


def test_good_grid_passes():
    result = validate_grid(GOOD_GRID, legend_pairs={"#": "wall", ".": "floor"}, require_border=True)
    assert result.ok
    assert result.well_formed
    assert result.connected


def test_wrong_row_count_caught():
    bad = GOOD_GRID[:-1]
    errors = check_dimensions(bad)
    assert any("expected 12 rows" in e for e in errors)


def test_wrong_col_count_caught():
    bad = list(GOOD_GRID)
    bad[5] = bad[5][:-1]
    errors = check_dimensions(bad)
    assert any("row 5 has 23 cols" in e for e in errors)


def test_bad_glyph_caught():
    bad = list(GOOD_GRID)
    bad[5] = "X" + bad[5][1:]
    errors = check_glyph_whitelist(bad)
    assert any("unknown glyphs" in e for e in errors)


def test_legend_missing_entry_caught():
    errors = check_legend(GOOD_GRID, {"#": "wall"})  # missing '.'
    assert any("missing entries" in e for e in errors)


def test_legend_extra_entry_caught():
    errors = check_legend(GOOD_GRID, {"#": "wall", ".": "floor", "~": "water"})
    assert any("not in grid" in e for e in errors)


def test_disconnected_floor_caught():
    rows = [list(row) for row in GOOD_GRID]
    # split the floor corridor with a wall column partway across
    for y in range(1, GRID_H - 1):
        rows[y][GRID_W // 2] = "#"
    bad = ["".join(r) for r in rows]
    errors = check_connectivity(bad)
    assert any("disconnected" in e for e in errors)
    result = validate_grid(bad, legend_pairs={"#": "wall", ".": "floor"})
    assert not result.connected


def test_singleton_violation_caught():
    rows = [list(row) for row in GOOD_GRID]
    rows[1][2] = "@"
    rows[1][4] = "@"
    bad = ["".join(r) for r in rows]
    errors = check_singletons(bad)
    assert any("'@' appears 2 times" in e for e in errors)


def test_parse_training_string_roundtrip():
    text = (
        "<|prompt|> a small room <|map|> "
        + "\n".join(GOOD_GRID)
        + " <|legend|> #=wall .=floor <|end|>"
    )
    description, grid, legend_pairs = parse_training_string(text)
    assert description == "a small room"
    assert grid == GOOD_GRID
    assert legend_pairs == {"#": "wall", ".": "floor"}


def test_validate_example_end_to_end():
    text = (
        "<|prompt|> a small room <|map|> "
        + "\n".join(GOOD_GRID)
        + " <|legend|> #=wall .=floor <|end|>"
    )
    result = validate_example(text)
    assert result.ok


def test_validate_corpus_file_flags_bad_records(tmp_path):
    good_text = (
        "<|prompt|> a small room <|map|> "
        + "\n".join(GOOD_GRID)
        + " <|legend|> #=wall .=floor <|end|>"
    )
    rows = [list(row) for row in GOOD_GRID]
    rows[5][3] = "X"
    bad_grid = ["".join(r) for r in rows]
    bad_text = (
        "<|prompt|> a broken room <|map|> "
        + "\n".join(bad_grid)
        + " <|legend|> #=wall .=floor X=mystery <|end|>"
    )
    corpus_path = tmp_path / "corpus.txt"
    with open(corpus_path, "w") as f:
        f.write(json.dumps({"text": good_text}) + "\n")
        f.write(json.dumps({"text": bad_text}) + "\n")

    errors = validate_corpus_file(str(corpus_path))
    assert any("unknown glyphs" in e for e in errors)
    assert len(errors) == 1  # only the second record is bad


def test_legend_with_wrong_name_is_rejected():
    result = validate_grid(["#" * GRID_W] * GRID_H, legend_pairs={"#": "door"})
    assert not result.well_formed
