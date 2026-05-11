"""
pretrain the transformer LM on a text corpus (raw next-token prediction).
"""

import argparse
import math
import sys
from pathlib import Path

import torch

from tokenizer import Tokenizer
from model import TransformerLM


def get_lr(step: int, warmup_steps: int, max_steps: int, base_lr: float, min_lr: float) -> float:
    if step < warmup_steps:
        return base_lr * step / warmup_steps
    decay_ratio = (step - warmup_steps) / max(1, max_steps - warmup_steps)
    coeff = 0.5 * (1 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (base_lr - min_lr)


def save_checkpoint(name: str, model: torch.nn.Module, tokenizer: Tokenizer, opt: torch.optim.Optimizer, 
                    step: int, vocab_size: int, args: argparse.Namespace, seq_len: int, save_dir: Path):
   torch.save(
        {
            "step": step,
            "tokenizer": tokenizer.to_dict(),
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": opt.state_dict(),
            "config": {
                "vocab_size": vocab_size,
                "d_model": args.d_model,
                "num_heads": args.num_heads,
                "num_layers": args.num_layers,
                "d_ff": args.d_ff,
                "max_seq_len": seq_len,
            },
        },
        save_dir / f"ckpt_pretrain_{name}.pt",
    )


def main():
    parser = argparse.ArgumentParser(description="pretrain LLM on raw text")
    parser.add_argument("--data", type=str, default=None, help="Path to text file (or use demo data)")
    parser.add_argument("--tokenizer", type=str, default=None, help="Path to tokenizer.json (default: next to checkpoint or checkpoints/tokenizer.json)")
    parser.add_argument("--d_model", type=int, default=512, help="Model dimension")
    parser.add_argument("--num_heads", type=int, default=8, help="Attention heads")
    parser.add_argument("--num_layers", type=int, default=8, help="Transformer layers")
    parser.add_argument("--d_ff", type=int, default=2048, help="FFN hidden dim")
    parser.add_argument("--seq_len", type=int, default=256, help="Training sequence length")
    parser.add_argument("--batch_size", type=int, default=4, help="Batch size")
    parser.add_argument("--grad_accum", type=int, default=8, help="Gradient accumulation steps")
    parser.add_argument("--dropout", type=float, default=0.1, help="Dropout probability (default: 0.1)")
    parser.add_argument("--steps", type=int, default=15000, help="Training steps")
    parser.add_argument("--lr", type=float, default=4e-4, help="Peak learning rate")
    parser.add_argument("--warmup", type=int, default=1000, help="Warmup steps")
    parser.add_argument("--save_dir", type=str, default="checkpoints", help="Where to save (default: checkpoints/)")
    parser.add_argument("--save_every", type=int, default=1000, help="Save every N steps")
    parser.add_argument("--device", type=str, default=None, help="cpu, cuda, or mps")
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume from")
    args = parser.parse_args()

    if args.device:
        device = torch.device(args.device)
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    
    print(f"Using device: {device}")
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    # Load data
    if args.data and Path(args.data).exists():
        text = Path(args.data).read_text(encoding="utf-8", errors="replace")
    else:
        text = "The quick brown fox jumps over the lazy dog. " * 1000
        print("Using dummy data. Pass --data for your own corpus.")

    # Tokenizer
    if args.tokenizer:
        tokenizer_path = Path(args.tokenizer)
    else:
        tokenizer_path = save_dir / "tokenizer.json"

    if not tokenizer_path.exists():
        print(f"Tokenizer not found: {tokenizer_path}. Please train a tokenizer first.", file=sys.stderr)
        sys.exit(1)
        
    tokenizer = Tokenizer()
    tokenizer.load(tokenizer_path)

    vocab_size = len(tokenizer.token_to_id)
    print(f"Tokenizer ready. Vocab size: {vocab_size}")

    # Dataset
    print(f"Preparing corpus (Encoding)...")
    ids = tokenizer.encode(text)     
    ids_tensor = torch.tensor(ids, dtype=torch.long)  # Keep on CPU to save memory
    print(f"Corpus prepared: {len(ids_tensor)} tokens (stored on CPU).")
    
    seq_len = args.seq_len
    min_len = seq_len + 2
    if len(ids) < min_len:
        raise ValueError(f"Corpus too small.")

    def get_batch() -> tuple[torch.Tensor, torch.Tensor]:
        high = len(ids_tensor) - seq_len - 1
        starts = torch.randint(0, max(1, high), (args.batch_size,))
        x = torch.stack([ids_tensor[s : s + seq_len] for s in starts]).to(device)
        y = torch.stack([ids_tensor[s + 1 : s + seq_len + 1] for s in starts]).to(device)
        return x, y

    # Model
    print(f"Initializing model...")
    model = TransformerLM(
        vocab_size=vocab_size,
        d_model=args.d_model,
        num_heads=args.num_heads,
        num_layers=args.num_layers,
        d_ff=args.d_ff,
        max_seq_len=seq_len,
        dropout=args.dropout,
    )
    
    start_step = 1
    if args.resume and Path(args.resume).exists():
        print(f"Resuming from {args.resume}...")
        ckpt = torch.load(args.resume, map_location="cpu")
        model.load_state_dict(ckpt["model_state_dict"])
        start_step = ckpt["step"] + 1
        
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    if args.resume and "optimizer_state_dict" in ckpt:
        opt.load_state_dict(ckpt["optimizer_state_dict"])

    # Training loop
    print(f"Starting training loop for {args.steps} steps...")
    model.train()
    opt.zero_grad()

    update_step = start_step - 1

    start_micro_step = (start_step - 1) * args.grad_accum + 1
    total_micro_steps = args.steps * args.grad_accum + 1

    for micro_step in range(start_micro_step, total_micro_steps):

        x, y = get_batch()
        _, loss, _ = model(x, labels=y)

        loss = loss / args.grad_accum
        loss.backward()

        if micro_step % args.grad_accum == 0:

            update_step += 1

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

            lr = get_lr(update_step, args.warmup, args.steps, args.lr, args.lr * 0.1)
            for g in opt.param_groups:
                g["lr"] = lr

            opt.step()
            opt.zero_grad()

            if update_step % 100 == 0 or update_step == 1:
                print(f"step {update_step}  loss {(loss.item() * args.grad_accum):.4f}  lr {lr:.2e}")

            if update_step % args.save_every == 0 and update_step != args.steps:
                save_checkpoint(
                    f"step_{update_step}", model, tokenizer, opt,
                    update_step, vocab_size, args, seq_len, save_dir
                )
                print(f"Saved checkpoint at step {update_step}")

    save_checkpoint("final", model, tokenizer, opt, args.steps, vocab_size, args, seq_len, save_dir)
    print("Training done. Final checkpoint saved.")


if __name__ == "__main__":
    main()
