"""
Script to train a tokenizer on a dataset separately from model training.
"""
import argparse
import sys
from pathlib import Path

from tokenizer import Tokenizer

def main():
    parser = argparse.ArgumentParser(description="Train a BPE tokenizer")
    parser.add_argument("--data", type=str, required=True, help="Path to raw text corpus")
    parser.add_argument("--vocab_size", type=int, default=512, help="Target vocabulary size")
    parser.add_argument("--save_path", type=str, default="checkpoints/tokenizer.json", help="Where to save the tokenizer")
    args = parser.parse_args()

    data_path = Path(args.data)
    if not data_path.exists():
        print(f"Data file not found: {data_path}", file=sys.stderr)
        sys.exit(1)

    print(f"Reading corpus from {data_path}...")
    text = data_path.read_text(encoding="utf-8", errors="replace")
    
    tokenizer = Tokenizer(vocab_size=args.vocab_size)
    print(f"Fitting tokenizer on FULL corpus ({len(text)/1e6:.1f} MB) to reach vocab size {args.vocab_size}...")
    tokenizer.fit(text)

    save_path = Path(args.save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(save_path)
    print(f"Tokenizer saved to {save_path}")

if __name__ == "__main__":
    main()
