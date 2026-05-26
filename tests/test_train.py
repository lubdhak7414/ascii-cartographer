"""Training smoke test: a short CPU run should reduce loss, checkpoint, and resume."""

from __future__ import annotations

import subprocess
import sys

import torch

from ascii_cartographer.data.generate import generate_corpus
from ascii_cartographer.tokenizer import build_tokenizer
from ascii_cartographer.train import (
    encode_examples,
    get_batch,
    hard_eval,
    load_corpus_records,
    lr_schedule,
    split_corpus,
)
from ascii_cartographer.model import GPT, GPTConfig


def _build_smoke_corpus_and_tokenizer(tmp_path):
    corpus_path = tmp_path / "corpus.txt"
    generate_corpus(n=60, out_path=str(corpus_path), seed=0)
    tokenizer = build_tokenizer(str(corpus_path))
    tok_path = tmp_path / "tokenizer.json"
    tokenizer.save(str(tok_path))
    return str(corpus_path), str(tok_path), tokenizer


def test_lr_schedule_warmup_then_decay():
    peak = 1e-3
    assert lr_schedule(0, peak, warmup_steps=10, total_steps=100) == 0.0
    assert lr_schedule(10, peak, warmup_steps=10, total_steps=100) == peak
    end_lr = lr_schedule(100, peak, warmup_steps=10, total_steps=100)
    assert abs(end_lr - 0.1 * peak) < 1e-9


def test_get_batch_masks_padding(tmp_path):
    corpus_path, _, tokenizer = _build_smoke_corpus_and_tokenizer(tmp_path)
    texts = load_corpus_records(corpus_path)
    data = encode_examples(texts, tokenizer)
    x, y = get_batch(data, block_size=64, batch_size=4, device="cpu", pad_id=tokenizer.pad_id)
    assert x.shape == (4, 64)
    assert y.shape == (4, 64)
    # every padding position in the input has its target masked to -1
    assert (y[x == tokenizer.pad_id] == -1).all()


def test_split_corpus_is_seeded_and_disjoint(tmp_path):
    corpus_path, _, _ = _build_smoke_corpus_and_tokenizer(tmp_path)
    texts = load_corpus_records(corpus_path)
    train_a, val_a = split_corpus(texts, val_frac=0.2, seed=0)
    train_b, val_b = split_corpus(texts, val_frac=0.2, seed=0)
    assert train_a == train_b and val_a == val_b
    assert set(train_a).isdisjoint(set(val_a))
    assert len(train_a) + len(val_a) == len(texts)


def test_training_loop_smoke_and_resume(tmp_path):
    corpus_path, tok_path, tokenizer = _build_smoke_corpus_and_tokenizer(tmp_path)
    ckpt_path = tmp_path / "smoke.pt"

    cmd = [
        sys.executable, "-m", "ascii_cartographer.train",
        "--corpus", corpus_path,
        "--tokenizer", tok_path,
        "--steps", "20",
        "--batch-size", "4",
        "--n-layer", "2", "--n-head", "2", "--n-embd", "32", "--block-size", "128",
        "--eval-every", "10", "--log-every", "5", "--hard-eval-k", "4",
        "--out", str(ckpt_path), "--patience", "0",
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "train loss" in result.stdout
    assert "hard-eval" in result.stdout
    assert ckpt_path.exists()

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    assert ckpt["step"] > 0
    assert "optimizer" in ckpt

    # resume for a few more steps and confirm it picks up from the saved step
    cmd_resume = cmd + ["--resume", str(ckpt_path)]
    cmd_resume[cmd_resume.index("--steps") + 1] = "40"
    result2 = subprocess.run(cmd_resume, capture_output=True, text=True, timeout=300)
    assert result2.returncode == 0, result2.stdout + result2.stderr
    assert "resumed from" in result2.stdout
    ckpt2 = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    assert ckpt2["step"] > ckpt["step"]


def test_loss_decreases_over_many_steps(tmp_path):
    """Train a tiny model directly (in-process, no subprocess) long enough on a
    repeated single example that loss should clearly drop."""
    corpus_path, tok_path, tokenizer = _build_smoke_corpus_and_tokenizer(tmp_path)
    texts = load_corpus_records(corpus_path)
    data = encode_examples(texts, tokenizer)

    config = GPTConfig(vocab_size=tokenizer.vocab_size(), block_size=128, n_layer=2, n_head=2, n_embd=32, dropout=0.0)
    torch.manual_seed(0)
    model = GPT(config)
    optimizer = model.configure_optimizer(3e-3, 0.0, (0.9, 0.95))

    losses = []
    for step in range(60):
        x, y = get_batch(data, config.block_size, batch_size=8, device="cpu", pad_id=tokenizer.pad_id)
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())

    early_avg = sum(losses[:10]) / 10
    late_avg = sum(losses[-10:]) / 10
    assert late_avg < early_avg, f"loss did not decrease: early={early_avg:.3f} late={late_avg:.3f}"


def test_hard_eval_runs_and_returns_fractions(tmp_path):
    corpus_path, tok_path, tokenizer = _build_smoke_corpus_and_tokenizer(tmp_path)
    texts = load_corpus_records(corpus_path)
    config = GPTConfig(vocab_size=tokenizer.vocab_size(), block_size=128, n_layer=1, n_head=1, n_embd=16, dropout=0.0)
    model = GPT(config)
    result = hard_eval(model, tokenizer, texts, device="cpu", k=4, max_new_tokens=50)
    assert result.n_sampled == 4
    assert 0.0 <= result.well_formed_frac <= 1.0
    assert 0.0 <= result.connected_frac <= 1.0
