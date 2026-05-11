"""
Character-level / simple BPE-style tokenizer for the LLM.
Builds a vocabulary from text and encodes/decodes between text and token IDs.
"""

from collections import Counter
from pathlib import Path
import json
import re

class Tokenizer:
    """Simple tokenizer: character-level base with optional merge rules (BPE-like)."""

    INSTRUCTION = "<instruction>"   # instruction marker
    RESPONSE = "<response>"         # response marker
    EOS = "<eos>"                   # end-of-sequence, semantic
    UNK = "<unk>"                   # unknown token, internal use

    def __init__(self, vocab_size: int = 4096):
        self.vocab_size = vocab_size
        self.special = {self.INSTRUCTION: 0, self.RESPONSE: 1, self.EOS: 2, self.UNK: 3}
        self.id_to_token = {v: k for k, v in self.special.items()}
        self.token_to_id = dict(self.special)
        self._merge_rules: list[tuple[str, str]] = []  # (a, b) -> merge into ab

    def _build_from_text(self, text: str, target_vocab_size: int) -> None:
        """Build vocabulary using fast word-weighted BPE."""

        # 1. Count unique words (speed boost: scan text only once)
        word_counts = Counter(re.findall(r'\s*\w+|\S', text))
        
        # 2. Represent words as list of characters
        # Example: "the" -> ["t", "h", "e"]
        word_tokens = {word: list(word) for word in word_counts}
        
        # 3. Initial vocab from most frequent characters
        char_counts = Counter(text)
        # Heuristic: leave room for merges. At most target_vocab_size // 4 initial characters.
        # We prioritize printable ASCII, then fill the rest with most common characters.
        limit = target_vocab_size // 4
        
        # Start with common printable ASCII (32-126)
        initial_chars = {chr(i) for i in range(32, 127) if chr(i) in char_counts}
        
        # If we have too many, keep only the most frequent ones
        if len(initial_chars) > limit:
            initial_chars = set(c for c, _ in char_counts.most_common(limit))
        
        # If we have room, add other most frequent characters
        if len(initial_chars) < limit:
            for c, _ in char_counts.most_common(limit * 2):
                if c not in initial_chars:
                    initial_chars.add(c)
                if len(initial_chars) >= limit:
                    break
                    
        chars = sorted(list(initial_chars))

        for c in chars:
            if c not in self.token_to_id:
                idx = len(self.token_to_id)
                self.token_to_id[c] = idx
                self.id_to_token[idx] = c

        # 4. Iteratively find and merge most frequent pairs
        while len(self.token_to_id) < target_vocab_size:
            # Count pairs across all words, weighted by word frequency
            pairs = Counter()
            for word, tokens in word_tokens.items():
                count = word_counts[word]
                for i in range(len(tokens) - 1):
                    pair = (tokens[i], tokens[i+1])
                    pairs[pair] += count
            
            if not pairs:
                break
                
            (a, b), freq = pairs.most_common(1)[0]
            new_token = a + b
            
            # Stop if we hit a limit or no merges left
            if new_token in self.token_to_id:
                break
                
            idx = len(self.token_to_id)
            self.token_to_id[new_token] = idx
            self.id_to_token[idx] = new_token
            self._merge_rules.append((a, b))
            
            # Apply merge to our word dictionary (very fast)
            for word in list(word_tokens.keys()):
                tokens = word_tokens[word]
                new_toks = []
                i = 0
                while i < len(tokens):
                    if i < len(tokens)-1 and tokens[i] == a and tokens[i+1] == b:
                        new_toks.append(new_token)
                        i += 2
                    else:
                        new_toks.append(tokens[i])
                        i += 1
                word_tokens[word] = new_toks

    def fit(self, text: str, vocab_size: int | None = None) -> None:
        """Build vocabulary from text."""
        size = vocab_size or self.vocab_size
        self._build_from_text(text, size)

    def encode(self, text: str) -> list[int]:
        """Encode text to list of token IDs with word-level caching for speed."""
        if not self.token_to_id:
            raise RuntimeError("Tokenizer not fitted. Call fit() or load() first.")

        import re
        # Use a cache to store encoding of unique words
        if not hasattr(self, '_encode_cache'):
            self._encode_cache = {}

        def encode_word(word: str) -> list[str]:
            if word in self._encode_cache:
                return self._encode_cache[word]
            
            tokens = list(word)
            for a, b in self._merge_rules:
                if a not in tokens or b not in tokens:
                    continue
                new_tokens = []
                i = 0
                while i < len(tokens):
                    if i < len(tokens)-1 and tokens[i] == a and tokens[i+1] == b:
                        new_tokens.append(a+b)
                        i += 2
                    else:
                        new_tokens.append(tokens[i])
                        i += 1
                tokens = new_tokens
            self._encode_cache[word] = tokens
            return tokens

        # Split text into words and non-words (preserving whitespace/punc)
        # This keeps the logic identical to character-level but much faster
        parts = re.findall(r'\s*\w+|\S', text)
        all_tokens = []
        for part in parts:
            all_tokens.extend(encode_word(part))

        ids = [self.token_to_id.get(t, self.token_to_id[self.UNK]) for t in all_tokens]
        return ids

    def decode(self, ids: list[int]) -> str:
        """Decode list of token IDs to text."""
        out = []
        for i in ids:
            out.append(self.id_to_token.get(i, self.UNK))
        return "".join(out)

    def to_dict(self) -> dict:
        """
        Return a JSON-/checkpoint-serializable representation of the tokenizer.

        Note: we store merge rules as list-of-lists (not tuples) for maximum
        compatibility with safe checkpoint loading.
        """
        return {
            "vocab_size": int(self.vocab_size),
            "token_to_id": dict(self.token_to_id),
            "merge_rules": [list(r) for r in self._merge_rules],
        }

    def load_dict(self, data: dict) -> None:
        """Load tokenizer state from a dict (inverse of to_dict())."""
        self.vocab_size = int(data["vocab_size"])
        self.token_to_id = {k: int(v) for k, v in data["token_to_id"].items()}
        self.id_to_token = {v: k for k, v in self.token_to_id.items()}
        self._merge_rules = [tuple(r) for r in data.get("merge_rules", [])]

    @classmethod
    def from_dict(cls, data: dict) -> "Tokenizer":
        tok = cls(vocab_size=int(data.get("vocab_size", 256)))
        tok.load_dict(data)
        return tok

    def save(self, path: str | Path) -> None:
        """Save vocab and merge rules to JSON."""
        path = Path(path)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    def load(self, path: str | Path) -> None:
        """Load vocab and merge rules from JSON."""
        path = Path(path)
        data = json.loads(path.read_text(encoding="utf-8"))
        self.load_dict(data)
