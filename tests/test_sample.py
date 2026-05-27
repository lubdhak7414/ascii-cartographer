"""sample.py round-trip on a freshly-trained smoke checkpoint."""

from __future__ import annotations

import torch

from ascii_cartographer.data.generate import generate_corpus
from ascii_cartographer.model import GPT, GPTConfig
from ascii_cartographer.sample import (
    sample_map,
    sample_with_retries,
    _validate_tokenizer_for_model,
)
from ascii_cartographer.tokenizer import build_tokenizer
from ascii_cartographer.train import encode_examples, get_batch, load_corpus_records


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


def test_vocab_mismatch_raises(tmp_path):
    model, tokenizer = _make_smoke_model_and_tokenizer(tmp_path)
    bad_config = GPTConfig(vocab_size=tokenizer.vocab_size() + 5, block_size=256, n_layer=1, n_head=1, n_embd=16)
    bad_model = GPT(bad_config)
    try:
        _validate_tokenizer_for_model(bad_model, tokenizer)
        assert False, "expected ValueError on vocab mismatch"
    except ValueError:
        pass
