"""The one rule that must not be broken: char-level tokenization, specials atomic."""

from __future__ import annotations

import json

from ascii_cartographer.tokenizer import PAD_TOKEN, SPECIAL_TOKENS, CharTokenizer, build_tokenizer


def _write_corpus(tmp_path, texts):
    path = tmp_path / "corpus.txt"
    with open(path, "w") as f:
        for text in texts:
            f.write(json.dumps({"text": text}) + "\n")
    return str(path)


def _sample_training_string():
    grid_rows = ["#" * 24] + ["#" + "." * 22 + "#" for _ in range(10)] + ["#" * 24]
    return "<|prompt|> a small room <|map|> " + "\n".join(grid_rows) + " <|legend|> #=wall .=floor <|end|>"


def test_build_tokenizer_includes_all_specials(tmp_path):
    corpus = _write_corpus(tmp_path, [_sample_training_string()])
    tokenizer = build_tokenizer(corpus)
    for special in SPECIAL_TOKENS:
        assert tokenizer.token_to_id(special) is not None
    assert tokenizer.pad_id == tokenizer.token_to_id(PAD_TOKEN)


def test_encode_specials_are_atomic(tmp_path):
    corpus = _write_corpus(tmp_path, [_sample_training_string()])
    tokenizer = build_tokenizer(corpus)
    ids = tokenizer.encode("<|prompt|>")
    assert len(ids) == 1
    assert ids[0] == tokenizer.token_to_id("<|prompt|>")


def test_grid_region_is_one_token_per_char(tmp_path):
    """A run of identical glyphs must never collapse into fewer tokens."""
    corpus = _write_corpus(tmp_path, [_sample_training_string()])
    tokenizer = build_tokenizer(corpus)
    wall_run = "#" * 24
    ids = tokenizer.encode(wall_run)
    assert len(ids) == 24
    assert len(set(ids)) == 1  # every '#' maps to the same single-char id


def test_full_training_string_roundtrips(tmp_path):
    text = _sample_training_string()
    corpus = _write_corpus(tmp_path, [text])
    tokenizer = build_tokenizer(corpus)
    ids = tokenizer.encode(text)
    decoded = tokenizer.decode(ids)
    assert decoded == text

    # length accounting: 5 atomic specials replace their literal substrings, so the
    # id count is (char count) - (chars saved by collapsing each special to one id)
    saved = sum(text.count(s) * (len(s) - 1) for s in SPECIAL_TOKENS)
    assert len(ids) == len(text) - saved


def test_save_and_load_roundtrip(tmp_path):
    text = _sample_training_string()
    corpus = _write_corpus(tmp_path, [text])
    tokenizer = build_tokenizer(corpus)
    tok_path = tmp_path / "tokenizer.json"
    tokenizer.save(str(tok_path))
    loaded = CharTokenizer.load(str(tok_path))
    assert loaded.stoi == tokenizer.stoi
    assert loaded.encode(text) == tokenizer.encode(text)


def test_unknown_character_raises(tmp_path):
    corpus = _write_corpus(tmp_path, [_sample_training_string()])
    tokenizer = build_tokenizer(corpus)
    try:
        tokenizer.encode("☃")  # a snowman never seen in the corpus
        assert False, "expected ValueError"
    except ValueError:
        pass


def test_missing_pad_token_raises():
    tokenizer = CharTokenizer(stoi={"a": 0}, itos={0: "a"})
    try:
        _ = tokenizer.pad_id
        assert False, "expected ValueError"
    except ValueError:
        pass
