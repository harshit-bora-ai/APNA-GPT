# model.py
# Apna GPT - a tiny GPT-style transformer, written piece by piece.
# same overall design as GPT-2, just way smaller:
#   chars -> embeddings -> [attention + feedforward] x 4 -> scores for the next char

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPTConfig:
    vocab_size: int = 65
    block_size: int = 128   # how many past characters the model can see
    n_embd: int = 192       # size of the vector for each character
    n_head: int = 6         # attention heads per block (192 / 6 = 32 each)
    n_layer: int = 4        # number of blocks stacked on top of each other
    dropout: float = 0.1


class Head(nn.Module):
    # one head of self-attention, the most important part of the whole file

    def __init__(self, cfg, head_size):
        super().__init__()
        self.key = nn.Linear(cfg.n_embd, head_size, bias=False)
        self.query = nn.Linear(cfg.n_embd, head_size, bias=False)
        self.value = nn.Linear(cfg.n_embd, head_size, bias=False)
        self.dropout = nn.Dropout(cfg.dropout)

        # triangle of 1s, used to hide future characters
        # register_buffer = saved with the model but not trained
        mask = torch.tril(torch.ones(cfg.block_size, cfg.block_size))
        self.register_buffer("mask", mask)

    def forward(self, x):
        B, T, C = x.shape

        k = self.key(x)     # what do I have
        q = self.query(x)   # what am I looking for
        v = self.value(x)   # what I'll pass on if someone picks me

        # attention scores: how much each char cares about every other char
        # scaling by sqrt(head_size) stops softmax from getting too "peaky"
        scores = q @ k.transpose(-2, -1) / (k.shape[-1] ** 0.5)  # (B, T, T)

        # no looking into the future
        scores = scores.masked_fill(self.mask[:T, :T] == 0, float("-inf"))

        weights = F.softmax(scores, dim=-1)
        weights = self.dropout(weights)

        out = weights @ v  # weighted average of the values
        return out


class MultiHeadAttention(nn.Module):
    # a few heads running side by side, each one can learn a different pattern

    def __init__(self, cfg):
        super().__init__()
        head_size = cfg.n_embd // cfg.n_head
        self.heads = nn.ModuleList([Head(cfg, head_size) for _ in range(cfg.n_head)])
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x):
        # run every head, glue the outputs back together
        out = torch.cat([head(x) for head in self.heads], dim=-1)
        out = self.proj(out)
        return self.dropout(out)


class FeedForward(nn.Module):
    # attention = chars talking to each other
    # feedforward = each char thinking about what it just heard, on its own

    def __init__(self, cfg):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(cfg.n_embd, 4 * cfg.n_embd),   # go 4x wider (the gpt paper does this too)
            nn.GELU(),
            nn.Linear(4 * cfg.n_embd, cfg.n_embd),   # and back down
            nn.Dropout(cfg.dropout),
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    # one transformer block = attention + feedforward

    def __init__(self, cfg):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.n_embd)
        self.attn = MultiHeadAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.n_embd)
        self.ffwd = FeedForward(cfg)

    def forward(self, x):
        # "x = x + ..." is the residual connection. we ADD to x instead of
        # replacing it, so gradients have a shortcut back through the network.
        # without this, stacking blocks makes training fall apart
        x = x + self.attn(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x


class ApnaGPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg

        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)   # which char
        self.pos_emb = nn.Embedding(cfg.block_size, cfg.n_embd)   # where it is
        self.drop = nn.Dropout(cfg.dropout)

        self.blocks = nn.Sequential(*[Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.n_embd)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size)  # vector -> score for each char

        self.apply(self._init_weights)

    def _init_weights(self, module):
        # small random starting weights, same idea as gpt-2.
        # with pytorch defaults the starting loss was noticeably worse
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        if isinstance(module, nn.Linear) and module.bias is not None:
            nn.init.zeros_(module.bias)

    def num_params(self):
        return sum(p.numel() for p in self.parameters())

    def forward(self, idx, targets=None):
        B, T = idx.shape
        positions = torch.arange(T, device=idx.device)

        x = self.tok_emb(idx) + self.pos_emb(positions)   # meaning + position
        x = self.drop(x)
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)   # (B, T, vocab_size)

        if targets is None:
            return logits, None

        loss = F.cross_entropy(logits.view(B * T, -1), targets.view(B * T))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
                if temperature <= 0:
            raise ValueError("temperature must be greater than 0")
        for _ in range(max_new_tokens):
            # the model only knows block_size positions, so keep the last 128 chars
            context = idx[:, -self.cfg.block_size:]
            logits, _ = self(context)
            logits = logits[:, -1, :] / temperature   # just the last position

            # top-k: throw away everything except the k most likely chars
            if top_k is not None:
                top_vals, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < top_vals[:, [-1]]] = float("-inf")

            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, next_id], dim=1)
        return idx


if __name__ == "__main__":
    # smoke test: random input in, check the shapes and starting loss
    cfg = GPTConfig()
    model = ApnaGPT(cfg)
    print(f"params: {model.num_params() / 1e6:.2f}M")

    x = torch.randint(0, cfg.vocab_size, (2, 16))   # 2 fake sequences of 16 chars
    logits, loss = model(x, x)
    print("logits shape:", tuple(logits.shape))
    print(f"loss before training: {loss.item():.3f}")
    print("(should be close to ln(65) = 4.17, i.e. random guessing)")
