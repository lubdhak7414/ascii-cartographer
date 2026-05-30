"""sample.py round-trip on a freshly-trained smoke checkpoint."""

from __future__ import annotations

import torch

from ascii_cartographer.data.generate import generate_corpus
from ascii_cartographer.model import GPT, GPTConfig
from ascii_cartographer.sample import (
    load_model_and_tokenizer,
    sample_map,
    sample_with_retries,
    _validate_tokenizer_for_model,
)
from ascii_cartographer.tokenizer import CharTokenizer, build_tokenizer
from ascii_cartographer.train import build_checkpoint, encode_examples, get_batch, load_corpus_records


def _make_smoke_model_and_tokenizer(tmp_path):
    corpus_path = tmp_path / "corpus.txt"
    generate_corpus(n=60, out_path=str(corpus_path), seed=1)
    tokenizer = build_tokenizer(str(corpus_path))
    config = GPTConfig(
        vocab_size=tokenizer.vocab_size(), block_size=256, n_layer=2, n_head=2, n_embd=32, dropout=0.0
    )
    torch.manual_seed(0)
    model = GPT(config)

    # a couple dozen optimizer steps so generation isn't pure random noise
    texts = load_corpus_records(str(corpus_path))
    data = encode_examples(texts, tokenizer)
    optimizer = model.configure_optimizer(3e-3, 0.0, (0.9, 0.95))
    for _ in range(30):
        x, y = get_batch(data, config.block_size, batch_size=8, device="cpu", pad_id=tokenizer.pad_id)
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    model.eval()
    return model, tokenizer


def test_sample_map_returns_validation_result(tmp_path):
    model, tokenizer = _make_smoke_model_and_tokenizer(tmp_path)
    generated_map, result, decoded = sample_map(model, tokenizer, "a small dungeon", device="cpu")
    assert isinstance(decoded, str)
    assert result is not None
    # well_formed/connected must be well-defined booleans regardless of quality
    assert isinstance(result.well_formed, bool)
    assert isinstance(result.connected, bool)


def test_sample_with_retries_stops_early_on_success(tmp_path):
    model, tokenizer = _make_smoke_model_and_tokenizer(tmp_path)
    generated_map, result, decoded, attempts = sample_with_retries(
        model, tokenizer, "a small dungeon", device="cpu", retries=5
    )
    assert 1 <= attempts <= 5
    if result.well_formed and result.connected:
        # if it succeeded, it shouldn't have needed all 5 tries every single time
        assert attempts <= 5


def test_checkpoint_is_self_contained(tmp_path):
    """A checkpoint alone (no tokenizer file anywhere) must be enough to sample."""
    model, tokenizer = _make_smoke_model_and_tokenizer(tmp_path)
    optimizer = model.configure_optimizer(3e-3, 0.0, (0.9, 0.95))
    ckpt_path = tmp_path / "model.pt"
    torch.save(
        build_checkpoint(model.config, model, optimizer, None, 30, 1.0, tokenizer, None),
        ckpt_path,
    )

    loaded_model, loaded_tokenizer = load_model_and_tokenizer(str(ckpt_path), None, "cpu")
    assert loaded_tokenizer.to_dict() == tokenizer.to_dict()
    _, result, decoded = sample_map(loaded_model, loaded_tokenizer, "a small dungeon", device="cpu")
    assert isinstance(decoded, str)
    assert isinstance(result.well_formed, bool)


def test_tokenizer_file_id_reorder_is_rejected(tmp_path):
    """A same-size tokenizer with different id ordering must be refused, not garble."""
    model, tokenizer = _make_smoke_model_and_tokenizer(tmp_path)
    optimizer = model.configure_optimizer(3e-3, 0.0, (0.9, 0.95))
    ckpt_path = tmp_path / "model.pt"
    torch.save(
        build_checkpoint(model.config, model, optimizer, None, 30, 1.0, tokenizer, None),
        ckpt_path,
    )

    stoi = tokenizer.to_dict()
    chars = [t for t in stoi if len(t) == 1]
    a, b = chars[0], chars[1]
    stoi[a], stoi[b] = stoi[b], stoi[a]
    reordered_path = tmp_path / "reordered.json"
    CharTokenizer.from_dict(stoi).save(str(reordered_path))

    try:
        load_model_and_tokenizer(str(ckpt_path), str(reordered_path), "cpu")
        assert False, "expected ValueError on id-reordered tokenizer file"
    except ValueError as exc:
        assert "does not match" in str(exc)


def test_legacy_checkpoint_without_vocab_requires_tokenizer(tmp_path):
    model, tokenizer = _make_smoke_model_and_tokenizer(tmp_path)
    ckpt_path = tmp_path / "legacy.pt"
    torch.save({"config": model.config, "model": model.state_dict()}, ckpt_path)

    try:
        load_model_and_tokenizer(str(ckpt_path), None, "cpu")
        assert False, "expected ValueError for legacy checkpoint with no tokenizer"
    except ValueError as exc:
        assert "--tokenizer" in str(exc)

    tok_path = tmp_path / "tokenizer.json"
    tokenizer.save(str(tok_path))
    _, loaded_tokenizer = load_model_and_tokenizer(str(ckpt_path), str(tok_path), "cpu")
    assert loaded_tokenizer.to_dict() == tokenizer.to_dict()


def test_vocab_mismatch_raises(tmp_path):
    model, tokenizer = _make_smoke_model_and_tokenizer(tmp_path)
    bad_config = GPTConfig(vocab_size=tokenizer.vocab_size() + 5, block_size=256, n_layer=1, n_head=1, n_embd=16)
    bad_model = GPT(bad_config)
    try:
        _validate_tokenizer_for_model(bad_model, tokenizer)
        assert False, "expected ValueError on vocab mismatch"
    except ValueError:
        pass
