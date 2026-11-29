# bigram.py
# the simplest language model possible, mainly here as a baseline.
# it only looks at the CURRENT character and guesses the next one.
# no memory, no attention. the transformer later has to beat this loss.

import torch
import torch.nn as nn
import torch.nn.functional as F

from tokenizer import CharTokenizer

torch.manual_seed(42)  # so I get the same numbers every run

# settings
batch_size = 32   # how many chunks per training step
block_size = 8    # length of each chunk
max_steps = 3000
learning_rate = 1e-2


def get_batch(data):
    # random start positions
    starts = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[s : s + block_size] for s in starts])
    # y is x shifted one to the right, i.e. "the next char" for every position
    y = torch.stack([data[s + 1 : s + block_size + 1] for s in starts])
    return x, y


class BigramModel(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        # basically a vocab x vocab lookup table
        # row i = scores for what comes after char i
        self.table = nn.Embedding(vocab_size, vocab_size)

    def forward(self, idx, targets=None):
        logits = self.table(idx)  # (batch, time, vocab)

        if targets is None:
            return logits, None

        # cross_entropy wants (N, C) so flatten batch and time together
        B, T, C = logits.shape
        loss = F.cross_entropy(logits.view(B * T, C), targets.view(B * T))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, n_new):
        for _ in range(n_new):
            logits, _ = self(idx)
            last = logits[:, -1, :]          # only care about the last position
            probs = F.softmax(last, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, next_id], dim=1)
        return idx


if __name__ == "__main__":
    train_data = torch.load("data/train.pt")
    val_data = torch.load("data/val.pt")
    tok = CharTokenizer.load("data/vocab.json")

    model = BigramModel(tok.vocab_size)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

    for step in range(max_steps):
        xb, yb = get_batch(train_data)
        _, loss = model(xb, yb)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if step % 500 == 0:
            print(f"step {step} | loss {loss.item():.3f}")

    # check on val data (text the model never trained on)
    # averaging a few batches because one batch is pretty noisy
    with torch.no_grad():
        val_losses = []
        for _ in range(20):
            xb, yb = get_batch(val_data)
            _, l = model(xb, yb)
            val_losses.append(l.item())
    val_loss = sum(val_losses) / len(val_losses)
    print(f"\nval loss: {val_loss:.3f}   <-- note this down, the transformer needs to beat it")

    # let it write something (spoiler: it's mostly nonsense)
    start = torch.zeros((1, 1), dtype=torch.long)
    out = model.generate(start, 300)[0].tolist()
    print("\nsample text:\n")
    print(tok.decode(out))
