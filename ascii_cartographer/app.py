"""Gradio demo: description in, colored map out, validator badges shown."""

from __future__ import annotations

import argparse
import html

import torch

from ascii_cartographer.glyphs import GLYPH_NAMES
from ascii_cartographer.model import GPT
from ascii_cartographer.sample import load_model_and_tokenizer, sample_with_retries
from ascii_cartographer.tokenizer import CharTokenizer

try:
    import gradio as gr
except ImportError as exc:  # pragma: no cover - exercised only without the demo extra
    raise ImportError(
        "gradio is required for the demo UI. Install with: pip install -e '.[demo]'"
    ) from exc

# One display color per glyph; anything not listed here (there shouldn't be anything)
# falls back to a neutral gray in _render_html.
_GLYPH_COLORS = {
    "#": "#8a8a8a",  # wall
    ".": "#d8d0c0",  # floor
    "+": "#c98a3e",  # door
    ">": "#f2d43d",  # stairs
    "~": "#3f7fbf",  # water
    "T": "#3f9d4e",  # tree
    "^": "#a5674a",  # mountain
    "@": "#e0432f",  # start
}

_EXAMPLE_PROMPTS = [
    "a small castle ruin hidden in a dense forest",
    "a cramped four-room dungeon with a flooded eastern hall",
    "a winding natural cave with a treasure chamber deep at its end",
    "an open grassy plain",
    "a narrow winding tunnel carved through rock",
]


def _render_html(grid_text: str) -> str:
    """Monospace grid with per-glyph background colors, one <span> per character."""
    rows_html = []
    for row in grid_text.split("\n"):
        spans = []
        for ch in row:
            color = _GLYPH_COLORS.get(ch, "#555555")
            spans.append(
                f'<span style="background:{color};color:#111;padding:0 1px;">'
                f"{html.escape(ch)}</span>"
            )
        rows_html.append("".join(spans))
    body = "<br/>".join(rows_html)
    return (
        '<div style="font-family: ui-monospace, Menlo, Consolas, monospace; '
        'font-size: 16px; line-height: 1.3; white-space: pre;">' + body + "</div>"
    )


def _badge(label: str, ok: bool) -> str:
    color = "#2e7d32" if ok else "#c62828"
    mark = "✓" if ok else "✗"
    return (
        f'<span style="display:inline-block;padding:2px 10px;margin-right:8px;'
        f"border-radius:12px;background:{color};color:white;font-weight:600;"
        f'font-family:sans-serif;">{mark} {label}</span>'
    )


def _load_model(checkpoint: str, tokenizer_path: str | None, device: str) -> tuple[GPT, CharTokenizer]:
    return load_model_and_tokenizer(checkpoint, tokenizer_path, device)


def build_app(model: GPT, tokenizer: CharTokenizer, device: str) -> "gr.Blocks":
    """Construct the Gradio Blocks app."""

    def generate(description: str, temperature: float, retries: int) -> tuple[str, str, str]:
        if not description.strip():
            return "", "", "Enter a description above"
        generated_map, result, decoded, attempts = sample_with_retries(
            model, tokenizer, description.strip(), device, temperature, int(retries)
        )
        badges = _badge("well-formed", result.well_formed) + _badge("connected", result.connected)
        if generated_map is not None:
            grid_html = _render_html(generated_map.to_text())
            legend_text = "  ".join(
                f"{glyph}={GLYPH_NAMES.get(glyph, name)}"
                for glyph, name in generated_map.legend_pairs().items()
            ) or "(no legend)"
        else:
            grid_html = f"<pre>{html.escape(decoded)}</pre>"
            legend_text = "(model output did not parse into a grid)"
        info = f"attempts: {attempts}  |  {legend_text}"
        return grid_html, badges, info

    with gr.Blocks(title="ASCII Cartographer") as demo:
        gr.Markdown(
            "# ASCII Cartographer\n"
            "Describe a place; a tiny from-scratch transformer draws it as a 24x12 "
            "ASCII map. Validator badges show whether the sample is structurally sound "
            "and fully connected. The badges are the model's real hit rate."
        )
        with gr.Row():
            with gr.Column(scale=1):
                description = gr.Textbox(
                    label="Description",
                    placeholder=_EXAMPLE_PROMPTS[0],
                    lines=2,
                )
                temperature = gr.Slider(minimum=0.1, maximum=1.5, value=0.8, step=0.05, label="Temperature")
                retries = gr.Slider(minimum=1, maximum=10, value=3, step=1, label="Retries until valid")
                generate_btn = gr.Button("Generate", variant="primary")
                gr.Markdown("### Examples")
                for example in _EXAMPLE_PROMPTS:
                    gr.Button(example, size="sm").click(lambda e=example: e, outputs=description)
            with gr.Column(scale=1):
                badges_out = gr.HTML(label="Validator verdict")
                map_out = gr.HTML(label="Map")
                info_out = gr.Textbox(label="Legend / info", interactive=False)

        generate_btn.click(
            generate, inputs=[description, temperature, retries], outputs=[map_out, badges_out, info_out]
        )
        description.submit(
            generate, inputs=[description, temperature, retries], outputs=[map_out, badges_out, info_out]
        )

    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="checkpoints/model.pt")
    parser.add_argument(
        "--tokenizer", default=None,
        help="tokenizer.json path (optional: checkpoints embed their vocab)",
    )
    parser.add_argument("--device", default=None, help="cpu, cuda, or mps (auto-detected if omitted)")
    parser.add_argument("--share", action="store_true", help="create a public Gradio link")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()

    if args.device:
        device = args.device
    else:
        device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

    print(f"loading model from {args.checkpoint} (device={device})")
    model, tokenizer = _load_model(args.checkpoint, args.tokenizer, device)
    print(f"model loaded: {model.num_params() / 1e6:.2f}M params, vocab={tokenizer.vocab_size()}")

    demo = build_app(model, tokenizer, device)
    demo.launch(server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
