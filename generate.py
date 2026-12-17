"""
Generate text with a trained model (pretrained or instructuned).
"""

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import load_file

from tokenizer import Tokenizer
from model import TransformerLM


def read_checkpoint(path: Path) -> dict:
    """Read a training checkpoint (.pt), or a folder holding model.safetensors, config.json and tokenizer.json."""
    if path.suffix == ".pt":
        return torch.load(path, map_location="cpu", weights_only=True)
    folder = path if path.is_dir() else path.parent
    weights = load_file(path / "model.safetensors" if path.is_dir() else path)
    # Saved once, because the output layer shares the embedding weights
    weights["lm_head.weight"] = weights["embed.weight"]
    return {
        "model_state_dict": weights,
        "config": json.loads((folder / "config.json").read_text()),
        "tokenizer": json.loads((folder / "tokenizer.json").read_text(encoding="utf-8")),
    }


def load_model_and_tokenizer(
    ckpt_path: str | Path,
    device: str = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"),
    quantize: bool = False,
) -> tuple[TransformerLM, Tokenizer]:
    ckpt_path = Path(ckpt_path)
    ckpt = read_checkpoint(ckpt_path)
    if "tokenizer" in ckpt:
        tokenizer = Tokenizer.from_dict(ckpt["tokenizer"])
    else:
        ckpt_dir = ckpt_path.parent
        tokenizer_path = ckpt_dir / "tokenizer.json"
        if not tokenizer_path.exists():
            raise FileNotFoundError(
                f"Tokenizer not found in checkpoint and file missing: {tokenizer_path}"
            )
        tokenizer = Tokenizer()
        tokenizer.load(tokenizer_path)

    config = ckpt["config"]
    model = TransformerLM(
        vocab_size=config["vocab_size"],
        d_model=config["d_model"],
        num_heads=config["num_heads"],
        num_layers=config["num_layers"],
        d_ff=config["d_ff"],
        max_seq_len=config["max_seq_len"],
    )
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    if quantize and device == "cpu":
        model = torch.ao.quantization.quantize_dynamic(
            model, {torch.nn.Linear}, dtype=torch.qint8, inplace=False
        )
    model = model.to(device)
    model.eval()
    return model, tokenizer


def main():
    parser = argparse.ArgumentParser(description="Generate text with trained LLM")
    parser.add_argument("--checkpoint", type=str, default="weights", help="Folder with model.safetensors, config.json and tokenizer.json, or a .pt training checkpoint")
    parser.add_argument("--prompt", type=str, default="The ", help="Text prompt")
    parser.add_argument("--max_tokens", type=int, default=256, help="Max new tokens to generate")
    parser.add_argument("--temperature", type=float, default=0.8, help="Sampling temperature")
    parser.add_argument("--top_k", type=int, default=40, help="Top-k sampling (0 = no limit)")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    parser.add_argument("--quantize", action="store_true", help="Use int8 dynamic quantization (CPU only, smaller/faster)")
    args = parser.parse_args()

    model, tokenizer = load_model_and_tokenizer(args.checkpoint, args.device, quantize=args.quantize)

    instruction_id = tokenizer.token_to_id.get(Tokenizer.INSTRUCTION)
    response_id = tokenizer.token_to_id.get(Tokenizer.RESPONSE)

    instruction_ids = tokenizer.encode(' ' + args.prompt)

    ids = [instruction_id, *instruction_ids, response_id]
    
    input_ids = torch.tensor([ids], dtype=torch.long, device=args.device)

    eos_id = tokenizer.token_to_id.get(Tokenizer.EOS)

    out_ids = model.generate(
        input_ids,
        max_new_tokens=args.max_tokens,
        temperature=args.temperature,
        top_k=args.top_k if args.top_k > 0 else None,
        eos_id=eos_id,
    )

    text = tokenizer.decode(out_ids[0].tolist())
    print(text.lstrip())


if __name__ == "__main__":
    main()
