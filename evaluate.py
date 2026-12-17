"""
Loss on held-out TinyStories (the validation split, which training never reads), next to the loss on stories
the model was trained on. Both are random samples, because neither split is in random order. The fine-tuned model is scored on the story it should write after the prompt,
leaving out the opening sentence, which it only has to copy. Each story is cut at the context length.
"""

import argparse
import math
import random

import torch
from datasets import load_dataset

from generate import load_model_and_tokenizer
from make_stories import clean_story, make_pair
from tokenizer import Tokenizer


def load_stories(split: str) -> list[str]:
    """Usable stories of a split, filtered as in make_stories.py."""
    stories = [clean_story(text) for text in load_dataset("roneneldan/TinyStories", split=split)["text"]]
    return [s for s in stories if len(s) >= 150 and make_pair(s)]


def encode_pair(story: str, tok: Tokenizer) -> tuple[list[int], list[int]]:
    """Inputs and labels in the fine-tuning format. Labels are -100 for the prompt and the copied opening."""
    instruction, response = make_pair(story)
    opening = instruction.split(": ", 1)[1]
    prompt = [tok.special[tok.INSTRUCTION], *tok.encode(" " + instruction), tok.special[tok.RESPONSE]]
    ids = prompt + tok.encode(" " + response) + [tok.special[tok.EOS]]
    skip = len(prompt) + len(tok.encode(" " + opening))
    return ids[:-1], [-100] * (skip - 1) + ids[skip:]


def encode_plain(story: str, tok: Tokenizer) -> tuple[list[int], list[int]]:
    """Inputs and labels for a model that has only been pretrained: next token over the whole story."""
    ids = tok.encode(story)
    return ids[:-1], ids[1:]


@torch.no_grad()
def mean_loss(model, examples, device: str, batch_size: int = 16) -> tuple[float, int]:
    total, count = 0.0, 0
    size = model.max_seq_len
    examples = sorted(examples, key=lambda e: len(e[0]))
    for i in range(0, len(examples), batch_size):
        batch = [(x[:size], y[:size]) for x, y in examples[i : i + batch_size]]
        width = max(len(x) for x, _ in batch)
        x = torch.tensor([x + [0] * (width - len(x)) for x, _ in batch], device=device)
        y = torch.tensor([y + [-100] * (width - len(y)) for _, y in batch], device=device)
        n = int((y != -100).sum())
        if n == 0:
            continue
        _, loss, _ = model(x, labels=y)
        total += loss.item() * n
        count += n
    return total / count, count


@torch.no_grad()
def opening_kept(model, tok: Tokenizer, stories: list[str], device: str) -> float:
    """Share of sampled stories that start with exactly the sentence the prompt asked for."""
    kept = 0
    for story in stories:
        instruction, _ = make_pair(story)
        opening = tok.encode(" " + instruction.split(": ", 1)[1])
        prompt = [tok.special[tok.INSTRUCTION], *tok.encode(" " + instruction), tok.special[tok.RESPONSE]]
        out = model.generate(torch.tensor([prompt], device=device), len(opening), 0.8, 40, tok.special[tok.EOS])
        kept += out[0].tolist() == opening
    return kept / len(stories)


def main():
    parser = argparse.ArgumentParser(description="Evaluate on held-out TinyStories")
    parser.add_argument("--checkpoint", type=str, default="weights")
    parser.add_argument("--plain", action="store_true", help="Score plain text, for a model that was only pretrained")
    parser.add_argument("--stories", type=int, default=5000)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    args = parser.parse_args()

    torch.manual_seed(0)
    model, tok = load_model_and_tokenizer(args.checkpoint, args.device)
    encode = encode_plain if args.plain else encode_pair
    train = load_stories("train[:50000]")  # the documents make_stories.py uses
    seen = set(train)  # some validation stories are exact copies of training ones
    held_out = [s for s in load_stories("validation") if s not in seen]
    train = random.Random(0).sample(train, args.stories)
    held_out = random.Random(0).sample(held_out, args.stories)

    for name, stories in (("training", train), ("held-out", held_out)):
        loss, count = mean_loss(model, [encode(s, tok) for s in stories], args.device)
        print(f"{name}: loss {loss:.3f}  perplexity {math.exp(loss):.2f}  ({len(stories):,} stories, {count:,} tokens)")
    if not args.plain:
        kept = opening_kept(model, tok, held_out[:500], args.device)
        print(f"starts with the requested sentence: {kept:.1%} of {len(held_out[:500])} held-out prompts")


if __name__ == "__main__":
    main()
