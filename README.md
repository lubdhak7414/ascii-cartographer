# ASCII Cartographer

A tiny GPT, trained from scratch, that draws. Give it a short description of a place and it emits a 24x12 ASCII roguelike map with correct walls, doors, water, and a legend.

```
prompt: a modest dungeon complex with 4 chambers, 6 doors linking its rooms with stairs down

###...#######.........##
###.@.+.....+.........##
##>......######.....####
...
<|legend|> #=wall .=floor +=door >=stairs @=start
```

Classic procedural algorithms will always beat a small transformer on raw map quality. That is not the point. The point is that a language model can learn spatial constraints from text alone, on a canvas small enough that a micro-model can track the geometry. And unlike most generative-text projects, quality here is measurable: every sampled map either passes the structural validators or it does not.

## How the pipeline works

1. **Generators** (`data/mapgen/`): BSP room-and-corridor dungeons, cellular-automata caves, drunkard's-walk tunnels, overworld terrain, and composite scenes (ruin in a forest, cave with a treasure chamber). All seeded and deterministic, all connected by construction.
2. **Self-describing prompts** (`data/describe.py`): the generator knows what it placed, so it writes the ground-truth description for free, from template banks so wording varies. Perfectly labeled data at zero labeling cost.
3. **Validators** (`data/validate.py`): exact 24x12 dimensions, glyph whitelist, legend consistency, and flood-fill connectivity. Run on every generated map, on every training eval, and in the demo.
4. **Char-level tokenizer**: one token per character, newline included, so grid column position maps directly to token position. BPE would merge glyph runs and destroy column arithmetic, so BPE never touches the corpus. The whole vocab is around 50 tokens.
5. **Model**: decoder-only transformer, 6 layers, 6 heads, 384 wide, block size 512, trained on `<|prompt|> ... <|map|> ... <|legend|> ... <|end|>` strings.

During training, every eval samples maps from held-out prompts and scores them with the validators. The %well-formed and %connected curves are the real progress metric, not val loss. Checkpoints embed the tokenizer vocab, so a trained `model.pt` is fully self-contained.

## Quickstart

```bash
python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"
source .venv/bin/activate

# generate and validate a corpus (seeded, reproducible)
python -m ascii_cartographer.data.generate --n 20000 --out data/corpus.txt
python -m ascii_cartographer.data.validate data/corpus.txt

# tokenizer, then train
python -m ascii_cartographer.tokenizer --corpus data/corpus.txt --out data/tokenizer.json
python -m ascii_cartographer.train --steps 8000 --batch-size 96

# draw something
python -m ascii_cartographer.sample "a winding cave with a pool of water" --retries 5
```

The sampler resamples until the validators pass or retries run out, and prints the validation verdict with the map.

## Training on a free GPU

`notebooks/train_kaggle.ipynb` runs the pipeline on a Kaggle or Colab T4/P100. fp16 autocast plus a GradScaler engage automatically on CUDA (no bf16 on those cards), and `--resume` restores model, optimizer, scaler, and step across capped sessions. A short demo run on a single GPU reaches roughly 94% well-formed and 87% connected on held-out prompts; longer runs improve both.

## Demo

```bash
pip install -e ".[demo]"
python -m ascii_cartographer
```

Gradio UI with a color-coded map render and live validator badges next to each generation, so the model's hit rate is part of the demo.

## Layout

```
ascii_cartographer/
  glyphs.py           fixed glyph set + 24x12 canvas, defined once
  data/mapgen/        bsp, caves, walk, overworld, composites
  data/describe.py    ground-truth description templates
  data/generate.py    corpus CLI (validates every map, reports reject rate)
  data/validate.py    dimensions, whitelist, legend, flood-fill connectivity
  tokenizer.py        hand-rolled char-level tokenizer
  model.py            decoder-only transformer
  train.py            resumable fp16 training loop + hard eval
  sample.py           description -> validated map
  app.py              gradio demo with validator badges
notebooks/train_kaggle.ipynb
tests/
```

`pytest` covers the generators (0% validator rejects across seeds), describer, validators, tokenizer round-trips, model, training smoke runs, and checkpoint self-containment.

## Known limits

Template-phrased prompts (the kind the corpus contains) work far better than free-form phrasing. A model this small learns the format and the geometry, not English. Phrase requests the way the describer would.

## License

MIT
