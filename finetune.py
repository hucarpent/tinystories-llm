"""
instructune a pretrained model: only loss on the response part.
Optimized version: Packs multiple instruction/response pairs to eliminate padding.
"""

import argparse
import json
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


def load_instruction_data(path: Path) -> list[tuple[str, str]]:
    """Load (instruction, response) pairs from JSONL or CSV."""
    path = Path(path)
    pairs = []
    text = path.read_text(encoding="utf-8", errors="replace").strip()
    if path.suffix.lower() == ".jsonl":
        for line in text.split("\n"):
            if not line.strip():
                continue
            obj = json.loads(line)
            pairs.append((obj["instruction"], obj["response"]))
    else:
        # Assume CSV: instruction,response header
        lines = text.split("\n")
        if not lines:
            return pairs
        for line in lines[1:]:
            parts = line.split(",", 1)
            if len(parts) >= 2:
                pairs.append((parts[0].strip(), parts[1].strip()))
    return pairs


def main():
    parser = argparse.ArgumentParser(description="instructune LLM (loss only on response)")
    parser.add_argument("--data", type=str, required=True, help="JSONL or CSV: instruction, response")
    parser.add_argument("--checkpoint", type=str, default=None, help="pretrained checkpoint (optional)")
    parser.add_argument("--tokenizer", type=str, default=None, help="Path to tokenizer.json")
    parser.add_argument("--seq_len", type=int, default=256, help="Max sequence length")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--grad_accum", type=int, default=8, help="Gradient accumulation steps")
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--lr", type=float, default=5e-5, help="Learning rate")
    parser.add_argument("--warmup", type=int, default=1000)
    parser.add_argument("--save_dir", type=str, default="checkpoints")
    parser.add_argument("--save_every", type=int, default=1000)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--dropout", type=float, default=0.1)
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

    pairs = load_instruction_data(Path(args.data))
    if not pairs:
        print("No instruction/response pairs found.", file=sys.stderr)
        sys.exit(1)

    ckpt = None
    if args.checkpoint and Path(args.checkpoint).exists():
        ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)

    # Resolve tokenizer
    tokenizer: Tokenizer | None = None
    if args.tokenizer:
        tokenizer_path = Path(args.tokenizer)
        tokenizer = Tokenizer()
        tokenizer.load(tokenizer_path)
    elif ckpt is not None and "tokenizer" in ckpt:
        tokenizer = Tokenizer.from_dict(ckpt["tokenizer"])
    else:
        tokenizer_path = Path("checkpoints") / "tokenizer.json"
        tokenizer = Tokenizer()
        tokenizer.load(tokenizer_path)

    vocab_size = len(tokenizer.token_to_id)
    instruction_id = tokenizer.token_to_id[Tokenizer.INSTRUCTION]
    response_id = tokenizer.token_to_id[Tokenizer.RESPONSE]
    eos_id = tokenizer.token_to_id[Tokenizer.EOS]

    # PACKING LOGIC: Concatenate everything into one big list of tokens and labels
    print("Packing instruction data...")
    all_tokens = []
    all_labels = [] # -100 for non-response tokens, actual token id for response parts

    for instruction, response in pairs:
        i_ids = tokenizer.encode(' ' + instruction)
        r_ids = tokenizer.encode(' ' + response)
        
        # Structure: [INST] {i_ids} [RESP] {r_ids} [EOS]
        full_ids = [instruction_id] + i_ids + [response_id] + r_ids + [eos_id]
        
        # Labels: we want to predict the next token. 
        # Loss should only be active for tokens that are part of the response or EOS.
        # Token at index j predicts token at index j+1.
        # So label[j] = full_ids[j+1] if j+1 is in response range.
        
        resp_idx = full_ids.index(response_id)
        
        # Calculate labels for this example
        example_labels = []
        for j in range(len(full_ids) - 1):
            next_token_idx = j + 1
            if next_token_idx > resp_idx:
                example_labels.append(full_ids[next_token_idx])
            else:
                example_labels.append(-100)
        
        all_tokens.extend(full_ids[:-1])
        all_labels.extend(example_labels)

    tokens_tensor = torch.tensor(all_tokens, dtype=torch.long, device=device)
    labels_tensor = torch.tensor(all_labels, dtype=torch.long, device=device)
    
    print(f"Packed {len(tokens_tensor)} tokens. Zero padding waste.")

    def get_batch():
        high = len(tokens_tensor) - args.seq_len
        starts = torch.randint(0, max(1, high), (args.batch_size,))
        x = torch.stack([tokens_tensor[s : s + args.seq_len] for s in starts])
        y = torch.stack([labels_tensor[s : s + args.seq_len] for s in starts])
        return x, y

    # Model
    if ckpt is not None:
        config = ckpt["config"]
        model = TransformerLM(
            vocab_size=config["vocab_size"],
            d_model=config["d_model"],
            num_heads=config["num_heads"],
            num_layers=config["num_layers"],
            d_ff=config["d_ff"],
            max_seq_len=args.seq_len,
            dropout=args.dropout,
        )
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
        save_config = {**config, "max_seq_len": args.seq_len, "dropout": args.dropout}
    else:
        model = TransformerLM(
            vocab_size=vocab_size,
            max_seq_len=args.seq_len,
            dropout=args.dropout,
        )
        save_config = {
            "vocab_size": vocab_size,
            "d_model": model.d_model,
            "num_heads": model.num_heads,
            "num_layers": model.num_layers,
            "d_ff": model.d_ff,
            "max_seq_len": args.seq_len,
            "dropout": args.dropout,
        }
    
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)

    model.train()
    opt.zero_grad()
    update_step = 0

    for micro_step in range(1, args.steps * args.grad_accum + 1):
        x, y = get_batch()
        _, loss, _ = model(x, labels=y)

        if loss is not None and torch.isfinite(loss).all():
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

            if update_step % 50 == 0 or update_step == 1:
                print(f"step {update_step}  loss {(loss.item() * args.grad_accum):.4f}  lr {lr:.2e}")

            if update_step % args.save_every == 0 and update_step != args.steps:
                path = save_dir / f"ckpt_instruct_step_{update_step}.pt"
                torch.save({"step": update_step, "model_state_dict": model.state_dict(), "config": save_config}, path)

    path = save_dir / "ckpt_instruct_final.pt"
    torch.save({"step": args.steps, "model_state_dict": model.state_dict(), "config": save_config}, path)
    print(f"Done. Final checkpoint: {path}")

if __name__ == "__main__":
    main()
