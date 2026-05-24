"""Hand-rolled char-level tokenizer.

One token per character, newline included, so grid column position maps directly
to token position. BPE merges over glyph runs would destroy that, so BPE never
touches the corpus. The five special tokens are single atomic ids, matched as
whole substrings before char fallback.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field

SPECIAL_TOKENS = ["<|prompt|>", "<|map|>", "<|legend|>", "<|end|>", "<|pad|>"]
PAD_TOKEN = "<|pad|>"


@dataclass
class CharTokenizer:
    """stoi/itos char vocabulary plus atomic handling of the special tokens above."""

    stoi: dict[str, int] = field(default_factory=dict)
    itos: dict[int, str] = field(default_factory=dict)

    @property
    def pad_id(self) -> int:
        if PAD_TOKEN not in self.stoi:
            raise ValueError(f"tokenizer is missing the required {PAD_TOKEN!r} special token")
        return self.stoi[PAD_TOKEN]

    def vocab_size(self) -> int:
        return len(self.stoi)

    def token_to_id(self, token: str) -> int | None:
        return self.stoi.get(token)

    def encode(self, text: str) -> list[int]:
        """Specials matched atomically, everything else one id per char."""
        ids = []
        i = 0
        n = len(text)
        while i < n:
            matched = None
            for special in SPECIAL_TOKENS:
                if text.startswith(special, i):
                    matched = special
                    break
            if matched is not None:
                ids.append(self.stoi[matched])
                i += len(matched)
                continue
            ch = text[i]
            if ch not in self.stoi:
                raise ValueError(f"character {ch!r} (U+{ord(ch):04X}) not in tokenizer vocab")
            ids.append(self.stoi[ch])
            i += 1
        return ids

    def decode(self, ids: list[int]) -> str:
        pieces = []
        for i in ids:
            if i not in self.itos:
                raise ValueError(f"id {i} not in tokenizer vocab")
            pieces.append(self.itos[i])
        return "".join(pieces)

    def to_dict(self) -> dict[str, int]:
        """Full stoi vocab; embedded in checkpoints so they stay self-contained."""
        return dict(self.stoi)

    @classmethod
    def from_dict(cls, stoi: dict[str, int]) -> "CharTokenizer":
        """Rebuild from a serialized stoi vocab."""
        stoi = {k: int(v) for k, v in stoi.items()}
        itos = {v: k for k, v in stoi.items()}
        return cls(stoi=stoi, itos=itos)

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"stoi": self.stoi}, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: str) -> "CharTokenizer":
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        return cls.from_dict(data["stoi"])


def build_tokenizer(corpus_path: str) -> CharTokenizer:
    """Char vocab from a JSONL corpus: specials first, then every observed char."""
    chars: set[str] = set()
    with open(corpus_path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line.strip():
                continue
            record = json.loads(line)
            text = record["text"]
            i = 0
            n = len(text)
            while i < n:
                matched_len = 0
                for special in SPECIAL_TOKENS:
                    if text.startswith(special, i):
                        matched_len = len(special)
                        break
                if matched_len:
                    i += matched_len
                else:
                    chars.add(text[i])
                    i += 1

    stoi: dict[str, int] = {}
    for special in SPECIAL_TOKENS:
        stoi[special] = len(stoi)
    for ch in sorted(chars):
        stoi[ch] = len(stoi)
    itos = {v: k for k, v in stoi.items()}
    return CharTokenizer(stoi=stoi, itos=itos)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", default="data/corpus.txt")
    parser.add_argument("--out", default="data/tokenizer.json")
    args = parser.parse_args()

    tokenizer = build_tokenizer(args.corpus)
    tokenizer.save(args.out)
    non_special = tokenizer.vocab_size() - len(SPECIAL_TOKENS)
    print(
        f"saved tokenizer ({tokenizer.vocab_size()} tokens: "
        f"{len(SPECIAL_TOKENS)} special + {non_special} char) to {args.out}"
    )


if __name__ == "__main__":
    main()
