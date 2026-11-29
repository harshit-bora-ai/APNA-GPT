# Apna GPT

Hi, I'm **Harshit Bora** 👋

I'm trying to create something of value by learning and building new projects with real consistency, and posting them here. As an AI Engineer, I'm working to keep up with the advancements artificial intelligence keeps bringing. This project is my attempt at making **my own GPT**.

## What this project is

Apna GPT is a small GPT-style language model I built from scratch in PyTorch, to understand how transformers actually work instead of just calling an API. There's no Hugging Face and no pretrained weights. Every layer, from the tokenizer to self-attention to the training loop, is written by hand.

It trains on tiny-shakespeare (about 1MB of text) and learns to write Shakespeare-style text one character at a time. It starts from pure random guessing and learns spelling, character names, line breaks and the rhythm of a play entirely from the data.

I followed along with Andrej Karpathy's ["Let's build GPT: from scratch, in code, spelled out"](https://www.youtube.com/watch?v=kCc8FmEb1nY) and then wrote my own version.

## Sample output

After 3000 training steps on a laptop CPU, with `python generate.py --prompt "ROMEO:"`. Not real words yet, but it picked up character names, line breaks, punctuation and the rhythm of a play entirely by itself.

```
ROMEO:
How the were melt turn ows than turns!

KING RICHARD II:
If thou wilt for it it with us of pader,
To prief, shall we one for me; look it your brother,
As are to your been fee and about oad;
And my sin may them men some wint.
```

## Results

| Model | Val loss |
|---|---|
| Bigram baseline (only sees the previous character) | 2.513 |
| **Apna GPT** (4 blocks, 6 heads, 1.8M params) | **1.599** |

Random guessing would give 4.17 (ln 65), so lower is better.

Training log (3000 steps, batch size 32, AdamW at lr 3e-4, about 27 minutes on CPU):

| Step | Train loss | Val loss |
|---|---|---|
| 0 | 4.158 | 4.163 |
| 500 | 2.176 | 2.210 |
| 1000 | 1.808 | 1.922 |
| 1500 | 1.612 | 1.783 |
| 2000 | 1.512 | 1.689 |
| 2500 | 1.448 | 1.646 |
| 3000 | 1.401 | 1.599 |

Val loss was still going down at step 3000, so a longer run (or a GPU) would do even better.

## Files

| File | What it does |
|---|---|
| `tokenizer.py` | character-level tokenizer, text to numbers and back |
| `prepare_data.py` | downloads the data, encodes it, 90/10 train/val split |
| `bigram.py` | baseline model to compare against |
| `model.py` | the transformer: self-attention, multi-head attention, feedforward, residual blocks |
| `train.py` | training loop, checks val loss as it goes, saves the best checkpoint |
| `generate.py` | loads the model and writes text (temperature + top-k sampling) |

## Run it yourself

```bash
python -m venv .venv
source .venv/bin/activate        # windows: .venv\Scripts\activate
pip install -r requirements.txt

python prepare_data.py
python bigram.py                 # baseline, about a minute
python train.py                  # the real thing, 20-40 min on cpu
python generate.py --prompt "ROMEO:" --tokens 500
```

To train on your own text, put any `.txt` file at `data/input.txt` and run `prepare_data.py` again.

## What I learned

- Attention is basically a weighted average, where the model learns the weights itself (query vs key).
- The causal mask is what makes it a generator: no peeking at future characters.
- Residual connections and LayerNorm are what let you stack blocks without training falling apart.
- Val loss matters more than train loss. It tells you whether the model is learning or just memorising.
