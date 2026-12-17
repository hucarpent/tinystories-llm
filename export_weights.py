"""
Turn a training checkpoint (.pt) into a folder to publish: model.safetensors, config.json and tokenizer.json.
Optimizer state is left out.
"""

import argparse
import json
from pathlib import Path

from safetensors.torch import save_file

from generate import load_model_and_tokenizer


def main():
    parser = argparse.ArgumentParser(description="Export a checkpoint to safetensors")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/ckpt_instruct_final.pt")
    parser.add_argument("--output", type=str, default="weights")
    args = parser.parse_args()

    model, tokenizer = load_model_and_tokenizer(args.checkpoint, "cpu")
    weights = model.state_dict()
    del weights["lm_head.weight"]  # same tensor as embed.weight; generate.py ties them again

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous() for k, v in weights.items()}, output / "model.safetensors")
    config = {
        "vocab_size": model.embed.num_embeddings,
        "d_model": model.d_model,
        "num_heads": model.num_heads,
        "num_layers": model.num_layers,
        "d_ff": model.d_ff,
        "max_seq_len": model.max_seq_len,
    }
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    tokenizer.save(output / "tokenizer.json")
    print(f"{sum(v.numel() for v in weights.values()):,} parameters written to {output}/")


if __name__ == "__main__":
    main()
