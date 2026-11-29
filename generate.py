# generate.py
# loads the trained model and makes it write text
#
#   python generate.py
#   python generate.py --prompt "ROMEO:" --tokens 500
#   python generate.py --temperature 1.2     (more creative / more chaotic)

import argparse

import torch

from model import ApnaGPT, GPTConfig
from tokenizer import CharTokenizer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", default="\n")
    parser.add_argument("--tokens", type=int, default=400)
    parser.add_argument("--temperature", type=float, default=0.8)  # lower = safer, higher = wilder
    parser.add_argument("--top_k", type=int, default=40)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # rebuild the model with the same settings it was trained with, then load the weights
    checkpoint = torch.load("checkpoints/apna_gpt.pt", map_location=device)
    model = ApnaGPT(GPTConfig(**checkpoint["config"])).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    tok = CharTokenizer.load("data/vocab.json")
    start_ids = tok.encode(args.prompt) or [0]   # empty prompt -> start from char 0
    idx = torch.tensor([start_ids], dtype=torch.long, device=device)

    out = model.generate(idx, args.tokens, temperature=args.temperature, top_k=args.top_k)
    print(tok.decode(out[0].tolist()))


if __name__ == "__main__":
    main()
