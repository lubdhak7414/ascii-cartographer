"""Training loop with a seeded per-example split and a validator-based hard eval.

Per-example padded batches with masked loss, best-val checkpointing, early stop,
fp16 autocast + GradScaler on cuda (T4/P100 lack bf16), warmup + cosine lr,
--resume, opt-in --compile. Every eval also samples maps from held-out prompts
and scores them with the structural validators.

Corpus is JSONL because a map grid is genuinely multi-line; JSON escaping keeps
one example per corpus line without a custom escape scheme.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from dataclasses import dataclass

import torch

from ascii_cartographer.data.validate import parse_training_string, validate_grid
from ascii_cartographer.model import GPT, GPTConfig
from ascii_cartographer.tokenizer import CharTokenizer


def load_corpus_records(corpus_path: str) -> list[str]:
    """Raw 'text' field of every JSONL record."""
    texts = []
    with open(corpus_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            texts.append(record["text"])
    return texts


def _split_key(text: str) -> str:
    """Same key for a map and its mirror image (--flip-augment writes both)."""
    try:
        _, grid, _ = parse_training_string(text)
    except ValueError:
        return text
    return min("\n".join(grid), "\n".join(row[::-1] for row in grid))


def split_corpus(
    texts: list[str], val_frac: float, seed: int
) -> tuple[list[str], list[str]]:
    """Seeded shuffle, split by map so mirrored copies never straddle the split."""
    groups: dict[str, list[str]] = {}
    for text in texts:
        groups.setdefault(_split_key(text), []).append(text)
    shuffled = list(groups.values())
    random.Random(seed).shuffle(shuffled)
    n_val = max(1, int(len(texts) * val_frac)) if val_frac > 0 else 0
    train: list[str] = []
    val: list[str] = []
    for i, group in enumerate(shuffled):
        # the last group always trains, so train is never empty
        hold_out = len(val) < n_val and i < len(shuffled) - 1
        (val if hold_out else train).extend(group)
    return train, val


def encode_examples(texts: list[str], tokenizer: CharTokenizer) -> list[torch.Tensor]:
    return [torch.tensor(tokenizer.encode(text), dtype=torch.long) for text in texts]


def get_batch(
    data: list[torch.Tensor], block_size: int, batch_size: int, device: str, pad_id: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """One window per example, padded to block_size, padding targets masked to -1."""
    examples, targets = [], []
    for _ in range(batch_size):
        example = data[torch.randint(len(data), ()).item()]
        if len(example) > block_size + 1:
            start = torch.randint(len(example) - block_size - 1, ()).item()
            window = example[start : start + block_size + 1]
        else:
            pad_len = block_size + 1 - len(example)
            window = torch.cat([example, torch.full((pad_len,), pad_id, dtype=torch.long)])
        x = window[:-1]
        y = window[1:].clone()
        y[x == pad_id] = -1
        y[y == pad_id] = -1
        examples.append(x)
        targets.append(y)
    x = torch.stack(examples)
    y = torch.stack(targets)
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_val_loss(
    model: GPT,
    data: list[torch.Tensor],
    batch_size: int,
    device: str,
    pad_id: int,
    batches: int = 32,
) -> float:
    model.eval()
    total = 0.0
    for _ in range(batches):
        x, y = get_batch(data, model.config.block_size, batch_size, device, pad_id)
        _, loss = model(x, y)
        total += loss.item()
    model.train()
    return total / batches


@dataclass
class HardEvalResult:
    n_sampled: int
    well_formed_frac: float
    connected_frac: float


@torch.no_grad()
def hard_eval(
    model: GPT,
    tokenizer: CharTokenizer,
    val_texts: list[str],
    device: str,
    k: int = 32,
    temperature: float = 0.8,
    max_new_tokens: int = 400,
) -> HardEvalResult:
    """Sample k maps from held-out prompts, score with the structural validators.

    This, not val loss, is the project's real progress metric.
    """
    model.eval()
    eos_id = tokenizer.token_to_id("<|end|>")
    prompts = random.Random(0).sample(val_texts, min(k, len(val_texts)))
    well_formed = 0
    connected = 0
    n_sampled = 0
    for text in prompts:
        description = text.split("<|prompt|>", 1)[-1].split("<|map|>", 1)[0].strip()
        prefix = f"<|prompt|> {description} <|map|>"
        idx = torch.tensor([tokenizer.encode(prefix)], device=device)
        out = model.generate(
            idx, max_new_tokens=max_new_tokens, temperature=temperature, top_k=20, eos_token=eos_id
        )
        decoded = tokenizer.decode(out[0].tolist())
        n_sampled += 1
        try:
            _, grid, legend_pairs = parse_training_string(decoded if "<|end|>" in decoded else decoded + " <|end|>")
        except ValueError:
            continue
        result = validate_grid(grid, legend_pairs=legend_pairs)
        if result.well_formed:
            well_formed += 1
        if result.connected:
            connected += 1
    model.train()
    denom = max(1, n_sampled)
    return HardEvalResult(
        n_sampled=n_sampled,
        well_formed_frac=well_formed / denom,
        connected_frac=connected / denom,
    )


def build_checkpoint(
    config: GPTConfig,
    model: GPT,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler | None,
    step: int,
    best_val: float,
    tokenizer: CharTokenizer,
    hard: HardEvalResult | None,
) -> dict:
    """Checkpoint dict with the full tokenizer vocab embedded.

    A regenerated vocab can reorder ids and garble every decode, so a checkpoint
    that depends on tokenizer.json surviving is unrecoverable once that file is
    lost. Embedding the vocab makes the checkpoint self-contained.
    """
    return {
        "config": config,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict() if scaler is not None and scaler.is_enabled() else None,
        "step": step,
        "best_val": best_val,
        "vocab": tokenizer.to_dict(),
        "hard_eval": None
        if hard is None
        else {
            "well_formed_frac": hard.well_formed_frac,
            "connected_frac": hard.connected_frac,
            "n_sampled": hard.n_sampled,
        },
    }


def lr_schedule(step: int, peak_lr: float, warmup_steps: int, total_steps: int) -> float:
    """Linear warmup, cosine decay to 10% of peak."""
    min_lr = 0.1 * peak_lr
    if step < warmup_steps:
        return peak_lr * step / max(warmup_steps, 1)
    progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
    progress = min(progress, 1.0)
    return min_lr + 0.5 * (peak_lr - min_lr) * (1 + math.cos(math.pi * progress))


def autodetect_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", default="data/corpus.txt")
    parser.add_argument("--tokenizer", default="data/tokenizer.json")
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--beta1", type=float, default=0.9)
    parser.add_argument("--beta2", type=float, default=0.95)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--warmup-frac", type=float, default=0.01)
    parser.add_argument("--val-frac", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument("--hard-eval-k", type=int, default=32)
    parser.add_argument(
        "--patience", type=int, default=8,
        help="stop after this many evals without val improvement (0 = never)",
    )
    parser.add_argument("--out", default="checkpoints/model.pt")
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--resume", default=None, help="checkpoint path to resume from")
    parser.add_argument("--compile", action="store_true", help="try torch.compile (falls back silently)")
    parser.add_argument("--n-layer", type=int, default=6)
    parser.add_argument("--n-head", type=int, default=6)
    parser.add_argument("--n-embd", type=int, default=384)
    parser.add_argument("--block-size", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.1)
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    device = autodetect_device()
    torch.manual_seed(args.seed)
    use_amp = device == "cuda"

    tokenizer = CharTokenizer.load(args.tokenizer)
    pad_id = tokenizer.pad_id

    texts = load_corpus_records(args.corpus)
    train_texts, val_texts = split_corpus(texts, args.val_frac, args.seed)
    train_data = encode_examples(train_texts, tokenizer)
    val_data = encode_examples(val_texts, tokenizer)
    train_tokens = sum(len(t) for t in train_data)
    val_tokens = sum(len(t) for t in val_data)
    print(
        f"train examples={len(train_data)} tokens={train_tokens}  "
        f"val examples={len(val_data)} tokens={val_tokens}"
    )

    start_step = 0
    best_val = float("inf")
    evals_since_best = 0

    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        if "vocab" in ckpt and ckpt["vocab"] != tokenizer.to_dict():
            raise SystemExit(
                f"tokenizer {args.tokenizer} differs from the one saved in {args.resume}; "
                "pass the original tokenizer, or start a new run without --resume"
            )
        config = ckpt["config"]
        model = GPT(config).to(device)
        model.load_state_dict(ckpt["model"])
        optimizer = model.configure_optimizer(args.lr, args.weight_decay, (args.beta1, args.beta2))
        optimizer.load_state_dict(ckpt["optimizer"])
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
        if ckpt.get("scaler") is not None:
            scaler.load_state_dict(ckpt["scaler"])
        start_step = ckpt.get("step", 0)
        best_val = ckpt.get("best_val", float("inf"))
        print(f"resumed from {args.resume} at step {start_step}, best_val={best_val:.4f}")
    else:
        config = GPTConfig(
            vocab_size=tokenizer.vocab_size(),
            block_size=args.block_size,
            n_layer=args.n_layer,
            n_head=args.n_head,
            n_embd=args.n_embd,
            dropout=args.dropout,
        )
        model = GPT(config).to(device)
        optimizer = model.configure_optimizer(args.lr, args.weight_decay, (args.beta1, args.beta2))
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    print(f"device={device}  amp={use_amp}  params={model.num_params() / 1e6:.2f}M")

    run_model = model
    if args.compile:
        try:
            run_model = torch.compile(model)
            print("torch.compile enabled")
        except Exception as exc:  # pragma: no cover
            print(f"torch.compile unavailable, falling back to eager: {exc}")
            run_model = model

    warmup_steps = max(1, int(args.steps * args.warmup_frac))
    model.train()
    t0 = time.time()
    last_hard_eval: HardEvalResult | None = None

    for step in range(start_step + 1, args.steps + 1):
        lr = lr_schedule(step, args.lr, warmup_steps, args.steps)
        for group in optimizer.param_groups:
            group["lr"] = lr

        x, y = get_batch(train_data, config.block_size, args.batch_size, device, pad_id)
        with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.float16):
            _, loss = run_model(x, y)
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip).item()
        scaler.step(optimizer)
        scaler.update()

        if step % args.log_every == 0:
            train_loss = loss.item()
            print(
                f"step {step:5d}  train loss {train_loss:.4f}  ppl {math.exp(min(train_loss, 20)):.2f}  "
                f"grad_norm {grad_norm:.3f}  lr {lr:.2e}  {time.time() - t0:.0f}s"
            )

        if len(val_data) and (step % args.eval_every == 0 or step == args.steps):
            val_loss = estimate_val_loss(model, val_data, args.batch_size, device, pad_id)
            hard = hard_eval(model, tokenizer, val_texts, device, k=args.hard_eval_k) if val_texts else None
            last_hard_eval = hard
            marker = ""
            if val_loss < best_val:
                best_val = val_loss
                evals_since_best = 0
                torch.save(
                    build_checkpoint(config, model, optimizer, scaler, step, best_val, tokenizer, hard),
                    args.out,
                )
                marker = "  (best, saved)"
            else:
                evals_since_best += 1
            gap = val_loss - loss.item()
            print(
                f"step {step:5d}  val loss {val_loss:.4f}  ppl {math.exp(min(val_loss, 20)):.2f}  "
                f"gap {gap:+.4f}{marker}"
            )
            if hard is not None:
                print(
                    f"           hard-eval: well_formed={hard.well_formed_frac:.1%}  "
                    f"connected={hard.connected_frac:.1%}  (n={hard.n_sampled})"
                )
            if args.patience and evals_since_best >= args.patience:
                print(f"early stop: no val improvement in {args.patience} evals")
                break

    if not len(val_data):
        torch.save(
            build_checkpoint(config, model, optimizer, scaler, args.steps, best_val, tokenizer, None),
            args.out,
        )
    print(f"best val loss {best_val:.4f}  checkpoint: {args.out}")
    if last_hard_eval is not None:
        print(
            f"final hard-eval: well_formed={last_hard_eval.well_formed_frac:.1%}  "
            f"connected={last_hard_eval.connected_frac:.1%}"
        )


if __name__ == "__main__":
    main()
