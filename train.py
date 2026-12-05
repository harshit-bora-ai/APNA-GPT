# train.py
# trains Apna GPT on whatever prepare_data.py saved in data/
#
#   python train.py               -> full run, ~20-40 min on a laptop cpu
#   python train.py --iters 500   -> quick run just to see it working

import argparse
import os
import time

import torch

from model import ApnaGPT, GPTConfig
from tokenizer import CharTokenizer


def pick_device():
    # use the gpu if there is one, otherwise cpu is fine (just slower)
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():  # apple m1/m2/m3
        return "mps"
    return "cpu"


def get_batch(data, block_size, batch_size, device):
    starts = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[s : s + block_size] for s in starts])
    y = torch.stack([data[s + 1 : s + block_size + 1] for s in starts])
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss(model, train_data, val_data, cfg, batch_size, device, eval_iters=50):
    # loss on a single batch jumps around a lot, so average over 50 batches
    model.eval()  # turns dropout off while we measure
    result = {}
    for name, data in [("train", train_data), ("val", val_data)]:
        losses = []
        for _ in range(eval_iters):
            x, y = get_batch(data, cfg.block_size, batch_size, device)
            _, loss = model(x, y)
            losses.append(loss.item())
        result[name] = sum(losses) / len(losses)
    model.train()  # dropout back on
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--iters", type=int, default=3000)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--eval_every", type=int, default=250)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = pick_device()
    print(f"training on: {device}")

        if not os.path.exists("data/vocab.json"):
        raise SystemExit("data not found, run: python prepare_data.py")

    tok = CharTokenizer.load("data/vocab.json")
    train_data = torch.load("data/train.pt")
    val_data = torch.load("data/val.pt")

    cfg = GPTConfig(vocab_size=tok.vocab_size)
    model = ApnaGPT(cfg).to(device)
    print(f"model has {model.num_params() / 1e6:.2f}M parameters\n")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    os.makedirs("checkpoints", exist_ok=True)

    best_val = float("inf")
    start_time = time.time()

    for step in range(args.iters + 1):

        # every few hundred steps: check progress and maybe save
        if step % args.eval_every == 0:
            losses = estimate_loss(model, train_data, val_data, cfg, args.batch_size, device)
            mins = (time.time() - start_time) / 60
            print(f"step {step:5d} | train {losses['train']:.3f} | val {losses['val']:.3f} | {mins:.1f} min")

            # only save when val loss is the best so far,
            # that way I always keep the version that does best on unseen text
            if losses["val"] < best_val:
                best_val = losses["val"]
                torch.save({"model": model.state_dict(), "config": cfg.__dict__}, "checkpoints/apna_gpt.pt")

        if step == args.iters:
            break

        # the actual training step
        x, y = get_batch(train_data, cfg.block_size, args.batch_size, device)
        _, loss = model(x, y)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        # gradient clipping, stops one weird batch from wrecking the weights
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

    print(f"\ndone! best val loss: {best_val:.3f}")
    print("saved to checkpoints/apna_gpt.pt, now try: python generate.py")


if __name__ == "__main__":
    main()
