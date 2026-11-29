# prepare_data.py
# downloads tiny shakespeare (~1MB), turns it into numbers and saves train/val splits
#
# if you want to train on your own text just put it at data/input.txt
# and run this again, it won't download anything in that case

import os
import urllib.request

import torch

from tokenizer import CharTokenizer

DATA_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
INPUT_FILE = "data/input.txt"

os.makedirs("data", exist_ok=True)

if not os.path.exists(INPUT_FILE):
    print("downloading tiny shakespeare...")
    urllib.request.urlretrieve(DATA_URL, INPUT_FILE)

with open(INPUT_FILE, encoding="utf-8") as f:
    text = f.read()

print(f"total characters: {len(text):,}")
print("first 200 chars look like this:\n")
print(text[:200])
print("-" * 40)

tok = CharTokenizer.from_text(text)
print(f"vocab size: {tok.vocab_size}")
print("all chars:", repr("".join(tok.chars)))

data = torch.tensor(tok.encode(text), dtype=torch.long)

# 90% train, 10% val
# the model never trains on val, so it tells us if it actually learned or just memorised
split = int(len(data) * 0.9)
train_data = data[:split]
val_data = data[split:]

torch.save(train_data, "data/train.pt")
torch.save(val_data, "data/val.pt")
tok.save("data/vocab.json")

print(f"\ntrain: {len(train_data):,} tokens | val: {len(val_data):,} tokens")
print("saved everything in data/")
