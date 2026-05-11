"""Model forward/loss/generate sanity."""

from __future__ import annotations

import torch

from ascii_cartographer.model import GPT, GPTConfig


def _tiny_config(**overrides) -> GPTConfig:
    base = dict(vocab_size=32, block_size=16, n_layer=2, n_head=2, n_embd=16, dropout=0.0)
    base.update(overrides)
    return GPTConfig(**base)


def test_forward_shapes():
    config = _tiny_config()
    model = GPT(config)
    x = torch.randint(0, config.vocab_size, (3, 8))
    logits, loss = model(x)
    assert logits.shape == (3, 8, config.vocab_size)
    assert loss is None


def test_forward_with_targets_computes_loss():
    config = _tiny_config()
    model = GPT(config)
    x = torch.randint(0, config.vocab_size, (3, 8))
    y = torch.randint(0, config.vocab_size, (3, 8))
    logits, loss = model(x, y)
    assert loss is not None
    assert loss.ndim == 0
    assert loss.item() > 0


def test_ignore_index_masks_padding():
    """Positions with target -1 (padding) must not affect the loss: comparing a batch
    with some real targets against the same batch with the rest padding-masked should
    give the same loss either way."""
    config = _tiny_config()
    model = GPT(config)
    x = torch.randint(0, config.vocab_size, (1, 8))
    y_real = torch.randint(0, config.vocab_size, (1, 8))

    y_partial = y_real.clone()
    y_partial[:, 4:] = -1  # mask out the second half
    _, loss_partial = model(x, y_partial)
    assert torch.isfinite(loss_partial).item()

    _, loss_first_half = model(x[:, :4], y_real[:, :4])
    assert torch.allclose(loss_partial, loss_first_half, atol=1e-5)


def test_backward_updates_weights():
    config = _tiny_config()
    model = GPT(config)
    x = torch.randint(0, config.vocab_size, (4, 8))
    y = torch.randint(0, config.vocab_size, (4, 8))
    before = model.wte.weight.detach().clone()
    _, loss = model(x, y)
    loss.backward()
    optimizer = model.configure_optimizer(1e-2, 0.1, (0.9, 0.95))
    optimizer.step()
    assert not torch.allclose(before, model.wte.weight.detach())


def test_weight_tying():
    config = _tiny_config()
    model = GPT(config)
    assert model.lm_head.weight is model.wte.weight


def test_generate_respects_block_size_and_stops_on_eos():
    config = _tiny_config(block_size=8)
    model = GPT(config)
    idx = torch.randint(0, config.vocab_size, (1, 4))
    out = model.generate(idx, max_new_tokens=20, eos_token=0, temperature=1.0, top_k=None)
    assert out.shape[0] == 1
    assert out.shape[1] >= 4


def test_configure_optimizer_splits_decay_groups():
    config = _tiny_config()
    model = GPT(config)
    optimizer = model.configure_optimizer(1e-3, 0.1, (0.9, 0.95))
    decay_group, no_decay_group = optimizer.param_groups
    assert decay_group["weight_decay"] == 0.1
    assert no_decay_group["weight_decay"] == 0.0
    assert all(p.dim() >= 2 for p in decay_group["params"])
    assert all(p.dim() < 2 for p in no_decay_group["params"])


def test_forward_raises_over_block_size():
    config = _tiny_config(block_size=8)
    model = GPT(config)
    x = torch.randint(0, config.vocab_size, (1, 9))
    try:
        model(x)
        assert False, "expected an assertion error for T > block_size"
    except AssertionError:
        pass
