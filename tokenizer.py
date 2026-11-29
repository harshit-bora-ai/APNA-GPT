# tokenizer.py
# super simple character level tokenizer
# every unique character in the text gets its own number, that's it.
# (gpt uses BPE which works on chunks of characters, maybe I'll try that later)

import json


class CharTokenizer:
    def __init__(self, chars):
        self.chars = sorted(set(chars))
        self.stoi = {}  # char -> id
        self.itos = {}  # id -> char
        for i, ch in enumerate(self.chars):
            self.stoi[ch] = i
            self.itos[i] = ch

    @classmethod
    def from_text(cls, text):
        return cls(text)

    @property
    def vocab_size(self):
        return len(self.chars)

    def encode(self, text):
        # skip chars we've never seen, otherwise generate.py crashes on weird prompts
        return [self.stoi[c] for c in text if c in self.stoi]

    def decode(self, ids):
        return "".join(self.itos[i] for i in ids)

    # saving the vocab so train.py and generate.py use the exact same mapping
    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.chars, f, ensure_ascii=False)

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as f:
            chars = json.load(f)
        return cls(chars)


if __name__ == "__main__":
    # quick check that encode -> decode gives back the same thing
    tok = CharTokenizer.from_text("hello duniya")
    print("vocab:", tok.chars)

    ids = tok.encode("hello")
    print("hello ->", ids)
    print(ids, "->", tok.decode(ids))
