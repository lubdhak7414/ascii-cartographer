"""data/generate.py: mixes generators, pre-validates, and writes a valid JSONL corpus."""

from __future__ import annotations

import json
import subprocess
import sys

from ascii_cartographer.data.generate import flip_horizontal, generate_corpus, make_training_string
from ascii_cartographer.data.mapgen import bsp
from ascii_cartographer.data.validate import validate_corpus_file


def test_generate_corpus_writes_n_valid_records(tmp_path):
    out_path = tmp_path / "corpus.txt"
    report = generate_corpus(n=150, out_path=str(out_path), seed=0)
    assert report.written == 150
    lines = out_path.read_text().strip().split("\n")
    assert len(lines) == 150
    for line in lines:
        record = json.loads(line)
        assert "text" in record

    errors = validate_corpus_file(str(out_path))
    assert not errors, errors[:5]


def test_generate_corpus_reports_kind_mix(tmp_path):
    out_path = tmp_path / "corpus.txt"
    report = generate_corpus(n=100, out_path=str(out_path), seed=2)
    assert sum(report.by_kind.values()) == 100
    assert len(report.by_kind) >= 3  # the mix should draw from multiple generator kinds


def test_generate_corpus_is_seeded_and_reproducible(tmp_path):
    out_a = tmp_path / "a.txt"
    out_b = tmp_path / "b.txt"
    generate_corpus(n=50, out_path=str(out_a), seed=7)
    generate_corpus(n=50, out_path=str(out_b), seed=7)
    assert out_a.read_text() == out_b.read_text()


def test_flip_horizontal_mirrors_grid_and_preserves_dims():
    m = bsp.generate(5)
    flipped = flip_horizontal(m)
    assert len(flipped.grid) == len(m.grid)
    assert all(len(row) == len(m.grid[0]) for row in flipped.grid)
    for original_row, flipped_row in zip(m.grid, flipped.grid):
        assert original_row == flipped_row[::-1]


def test_flip_augmented_corpus_is_valid(tmp_path):
    out_path = tmp_path / "corpus.txt"
    generate_corpus(n=100, out_path=str(out_path), seed=3, flip_augment=True)
    errors = validate_corpus_file(str(out_path))
    assert not errors, errors[:5]


def test_make_training_string_format():
    m = bsp.generate(1)
    text = make_training_string("a small dungeon", m)
    assert text.startswith("<|prompt|> a small dungeon <|map|> ")
    assert " <|legend|> " in text
    assert text.endswith(" <|end|>")


def test_generate_cli_exits_zero_and_writes_file(tmp_path):
    out_path = tmp_path / "corpus.txt"
    result = subprocess.run(
        [sys.executable, "-m", "ascii_cartographer.data.generate", "--n", "40", "--out", str(out_path), "--seed", "0"],
        capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert out_path.exists()
    assert "wrote 40 records" in result.stdout


def test_validate_cli_exits_nonzero_on_bad_corpus(tmp_path):
    corpus_path = tmp_path / "bad.txt"
    corpus_path.write_text(json.dumps({"text": "not a valid training string"}) + "\n")
    result = subprocess.run(
        [sys.executable, "-m", "ascii_cartographer.data.validate", str(corpus_path)],
        capture_output=True, text=True, timeout=30,
    )
    assert result.returncode != 0
    assert "FAIL" in result.stdout


def test_validate_cli_exits_zero_on_good_corpus(tmp_path):
    out_path = tmp_path / "corpus.txt"
    generate_corpus(n=20, out_path=str(out_path), seed=0)
    result = subprocess.run(
        [sys.executable, "-m", "ascii_cartographer.data.validate", str(out_path)],
        capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0
    assert "OK" in result.stdout
