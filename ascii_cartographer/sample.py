"""description -> map: build the prompt prefix, generate, validate, print the result."""

from __future__ import annotations

import argparse

import torch

from ascii_cartographer.data.validate import ValidationResult, parse_training_string, validate_grid
from ascii_cartographer.glyphs import GeneratedMap
from ascii_cartographer.model import GPT
from ascii_cartographer.tokenizer import CharTokenizer


def _validate_tokenizer_for_model(model: GPT, tokenizer: CharTokenizer) -> None:
    """Fail early when a checkpoint and tokenizer were not trained together."""
    if tokenizer.vocab_size() != model.config.vocab_size:
        raise ValueError(
            "checkpoint/tokenizer vocab mismatch: "
            f"checkpoint expects {model.config.vocab_size} tokens, "
            f"tokenizer has {tokenizer.vocab_size()}. "
            "Regenerate the tokenizer and retrain, or pass the tokenizer saved with this checkpoint."
        )


def load_model_and_tokenizer(
    checkpoint_path: str, tokenizer_path: str | None, device: str
) -> tuple[GPT, CharTokenizer]:
    """Load a model plus its tokenizer, preferring the vocab embedded in the checkpoint.

    A tokenizer file, if given, must match the embedded vocab exactly: same-size
    vocabs with different id ordering decode to garbage.
    """
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = GPT(ckpt["config"]).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    embedded = ckpt.get("vocab")
    tokenizer = CharTokenizer.from_dict(embedded) if embedded is not None else None
    if tokenizer_path is not None:
        file_tokenizer = CharTokenizer.load(tokenizer_path)
        if tokenizer is not None and file_tokenizer.to_dict() != tokenizer.to_dict():
            raise ValueError(
                f"tokenizer file {tokenizer_path} does not match the vocab embedded in "
                f"{checkpoint_path} (same-size vocabs can still disagree on id ordering). "
                "Drop --tokenizer to use the checkpoint's embedded vocab, or pass the "
                "tokenizer.json saved alongside this checkpoint."
            )
        tokenizer = tokenizer or file_tokenizer
    if tokenizer is None:
        raise ValueError(
            f"checkpoint {checkpoint_path} predates embedded vocabs and no --tokenizer "
            "was given; pass the tokenizer.json this checkpoint was trained with."
        )
    _validate_tokenizer_for_model(model, tokenizer)
    return model, tokenizer


def sample_map(
    model: GPT,
    tokenizer: CharTokenizer,
    description: str,
    device: str,
    temperature: float = 0.8,
    top_k: int | None = 20,
    max_new_tokens: int = 400,
) -> tuple[GeneratedMap | None, ValidationResult, str]:
    """One map for description; returns (map or None, ValidationResult, raw text)."""
    _validate_tokenizer_for_model(model, tokenizer)
    # the corpus is lowercase, so capitals are not in the vocab
    prefix = f"<|prompt|> {description.lower()} <|map|>"
    idx = torch.tensor([tokenizer.encode(prefix)], device=device)
    eos_id = tokenizer.token_to_id("<|end|>")
    out = model.generate(
        idx, max_new_tokens=max_new_tokens, temperature=temperature, top_k=top_k, eos_token=eos_id
    )
    decoded = tokenizer.decode(out[0].tolist())
    text_for_parse = decoded if "<|end|>" in decoded else decoded + " <|end|>"
    try:
        parsed_description, grid, legend_pairs = parse_training_string(text_for_parse)
    except ValueError as exc:
        return None, ValidationResult([f"format: {exc}"]), decoded

    result = validate_grid(grid, legend_pairs=legend_pairs)
    generated_map = None
    if len(grid) > 0:
        try:
            generated_map = GeneratedMap(grid=grid, kind="sampled", seed=0, features={})
        except ValueError:
            generated_map = None
    return generated_map, result, decoded


def sample_with_retries(
    model: GPT,
    tokenizer: CharTokenizer,
    description: str,
    device: str,
    temperature: float = 0.8,
    retries: int = 1,
) -> tuple[GeneratedMap | None, ValidationResult, str, int]:
    """Resample up to `retries` times, stopping as soon as one attempt is
    well-formed and connected. Returns the last attempt's outcome plus attempt count."""
    generated_map, result, decoded = None, ValidationResult(["no attempts made"]), ""
    attempts = 0
    for attempt in range(max(1, retries)):
        attempts = attempt + 1
        generated_map, result, decoded = sample_map(model, tokenizer, description, device, temperature)
        if result.well_formed and result.connected:
            break
    return generated_map, result, decoded, attempts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("description", help="e.g. 'a small castle ruin hidden in a dense forest'")
    parser.add_argument("--checkpoint", default="checkpoints/model.pt")
    parser.add_argument(
        "--tokenizer", default=None,
        help="tokenizer.json path (optional: checkpoints embed their vocab)",
    )
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--retries", type=int, default=1, help="resample until valid, up to N tries")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, tokenizer = load_model_and_tokenizer(args.checkpoint, args.tokenizer, device)
    generated_map, result, decoded, attempts = sample_with_retries(
        model, tokenizer, args.description, device, args.temperature, args.retries
    )

    print(f"prompt: {args.description}")
    print(f"attempts: {attempts}")
    if generated_map is not None:
        print(generated_map.to_text())
        print(generated_map.legend_line() if generated_map.glyphs_present() else "(no legend)")
    else:
        print("(model output did not parse into a grid)")
        print(decoded)
    print(f"well_formed: {result.well_formed}  connected: {result.connected}")
    if result.errors:
        print("validator errors:")
        for error in result.errors:
            print(f"  {error}")


if __name__ == "__main__":
    main()
