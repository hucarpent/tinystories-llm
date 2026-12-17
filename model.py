"""
GPT-style decoder-only transformer, built from scratch.
Optimized for performance: No-padding, Flash Attention (is_causal=True).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class RMSNorm(nn.Module):
    """Root mean square layer normalization (no mean subtraction, no bias)."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.scale = nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        rms = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return x * rms * self.scale


def rope_freqs(seq_len: int, d_k: int, device: torch.device, offset: int = 0) -> tuple[Tensor, Tensor]:
    """RoPE cos/sin for positions [offset, offset+seq_len). Returns (cos, sin) (1, 1, seq_len, d_k)."""
    inv_freq = 1.0 / (10000 ** (torch.arange(0, d_k, 2, device=device).float() / d_k))
    pos = torch.arange(offset, offset + seq_len, device=device).float()
    freqs = torch.outer(pos, inv_freq)
    cos = freqs.cos()
    sin = freqs.sin()
    # Match rotate_half: first half pairs with second half
    cos = torch.cat([cos, cos], dim=-1)
    sin = torch.cat([sin, sin], dim=-1)
    return cos.unsqueeze(0).unsqueeze(0), sin.unsqueeze(0).unsqueeze(0)


def _rotate_half(x: Tensor) -> Tensor:
    """Swap and negate halves of the last dimension for RoPE rotation."""
    x1, x2 = x[..., : x.size(-1) // 2], x[..., x.size(-1) // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(q_or_k: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Apply rotary embedding. q_or_k (B, H, T, d_k). cos, sin (1, 1, T, d_k)."""
    return (q_or_k * cos) + (_rotate_half(q_or_k) * sin)


class MultiHeadAttention(nn.Module):
    """Multi-head causal self-attention with RoPE and Flash Attention."""

    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: Tensor,
        position_offset: int = 0,
        past_kv: tuple[Tensor, Tensor] | None = None,
        rope_cos_sin: tuple[Tensor, Tensor] | None = None,
    ) -> tuple[Tensor, tuple[Tensor, Tensor] | None]:
        """
        x: (B, T, C). If past_kv is set, T is usually 1 (incremental step).
        position_offset: start position for RoPE (for KV cache).
        past_kv: (past_k, past_v) each (B, H, T_past, d_k). Return (output, new_kv).
        """
        B, T, C = x.shape
        q = self.W_q(x).view(B, T, self.num_heads, self.d_k).transpose(1, 2)   # (B, H, T, d_k)
        k = self.W_k(x).view(B, T, self.num_heads, self.d_k).transpose(1, 2)
        v = self.W_v(x).view(B, T, self.num_heads, self.d_k).transpose(1, 2)

        # RoPE: apply to q and to k (only the new k when using cache)
        cos, sin = rope_cos_sin
        q = apply_rope(q, cos, sin)
        k_new = apply_rope(k, cos, sin)

        if past_kv is not None:
            past_k, past_v = past_kv
            k = torch.cat([past_k, k_new], dim=2)
            v = torch.cat([past_v, v], dim=2)
        else:
            k = k_new

        # is_causal=True only works when Q and K have the same sequence length.
        # During KV-cache generation, Q has length 1 and K has length T_past + 1,
        # so we skip causality (a single new token can attend to all past tokens).
        use_causal = (q.size(2) == k.size(2))

        out = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=None,
            dropout_p=self.dropout.p if self.training else 0.0,
            is_causal=use_causal,
        )
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        out = self.W_o(out)
        return out, (k, v)


class FeedForward(nn.Module):
    """Position-wise FFN with SwiGLU activation: SwiGLU(x) = (SiLU(xW) ⊙ xV)U."""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        # SwiGLU uses two parallel projections: gate and up
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        # SwiGLU: (SiLU(x @ W_gate) ⊙ (x @ W_up)) @ W_down
        gate = F.silu(self.w_gate(x))  # SiLU is the Swish activation
        up = self.w_up(x)
        return self.w_down(self.dropout(gate * up))


class TransformerBlock(nn.Module):
    """Single decoder block: pre-norm self-attention + pre-norm FFN."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.ln1 = RMSNorm(d_model)
        self.attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.ln2 = RMSNorm(d_model)
        self.ff = FeedForward(d_model, d_ff, dropout)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: Tensor,
        position_offset: int = 0,
        past_kv: tuple[Tensor, Tensor] | None = None,
        rope_cos_sin: tuple[Tensor, Tensor] | None = None,
    ) -> tuple[Tensor, tuple[Tensor, Tensor] | None]:
        attn_out, new_kv = self.attn(self.ln1(x), position_offset, past_kv, rope_cos_sin)
        x = x + self.dropout(attn_out)
        x = x + self.dropout(self.ff(self.ln2(x)))
        return x, new_kv


class TransformerLM(nn.Module):
    """Decoder-only language model: embed -> pos -> N blocks -> ln -> lm_head."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 256,
        num_heads: int = 6,
        num_layers: int = 4,
        d_ff: int = 1024,
        max_seq_len: int = 128,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.d_model = d_model
        self.d_ff = d_ff
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.max_seq_len = max_seq_len

        self.embed = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, num_heads, d_ff, dropout)
            for _ in range(num_layers)
        ])
        self.ln_f = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.embed.weight  # weight tying

        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        """Initialize weights following GPT-2/LLaMA defaults."""
        if isinstance(module, nn.Linear):
            # Normal distribution for weights
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        input_ids: Tensor,
        labels: Tensor | None = None,
        position_offset: int = 0,
        past_key_values: list[tuple[Tensor, Tensor]] | None = None,
        use_cache: bool = False,
    ) -> tuple[Tensor, Tensor | None, list[tuple[Tensor, Tensor]] | None]:
        """
        input_ids: (B, T) token indices
        labels: (B, T) for loss
        position_offset: for RoPE when using KV cache (start position)
        past_key_values: list of (k, v) per layer for incremental decoding
        use_cache: if True, return present_key_values
        Returns: logits (B, T, V), loss (scalar or None), present_key_values (or None)
        """
        B, T = input_ids.shape
        if T > self.max_seq_len:
            input_ids = input_ids[:, -self.max_seq_len :]
            if labels is not None:
                labels = labels[:, -self.max_seq_len :]
            T = input_ids.shape[1]

        x = self.embed(input_ids)

        # Pre-calculate RoPE frequencies once for all layers
        d_k = self.d_model // self.num_heads
        rope_cos_sin = rope_freqs(T, d_k, input_ids.device, position_offset)

        present_kv: list[tuple[Tensor, Tensor]] | None = [] if use_cache else None
        for i, block in enumerate(self.blocks):
            past_kv = past_key_values[i] if past_key_values is not None else None
            x, new_kv = block(x, position_offset, past_kv, rope_cos_sin)
            if present_kv is not None and new_kv is not None:
                present_kv.append(new_kv)

        x = self.ln_f(x)
        logits = self.lm_head(x)

        loss = None
        if labels is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                labels.view(-1),
                ignore_index=-100,
                reduction="mean",
            )
        return logits, loss, present_kv

    @torch.no_grad()
    def generate(
        self,
        input_ids: Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = 40,
        eos_id: int | None = None,
    ) -> Tensor:
        """Auto-regressive generation with KV cache. input_ids: (B, T). Returns only the new tokens, (B, <= max_new_tokens)."""
        cache: list[tuple[Tensor, Tensor]] | None = None
        new_tokens = input_ids[:, :0]
        for _ in range(max_new_tokens):
            seq_len = input_ids.size(1)
            if seq_len > self.max_seq_len:
                # Truncate and drop cache (recompute from new prefix)
                input_ids = input_ids[:, -self.max_seq_len :]
                cache = None
            if cache is None:
                # Full forward for the whole sequence
                logits, _, cache = self.forward(input_ids, use_cache=True)
            else:
                # Incremental: only the last token
                logits, _, cache = self.forward(
                    input_ids[:, -1:],
                    position_offset=seq_len - 1,
                    past_key_values=cache,
                    use_cache=True,
                )
            logits = logits[:, -1, :] / max(temperature, 1e-8)
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, -1].unsqueeze(-1)] = float("-inf")
            probs = F.softmax(logits, dim=-1)
            next_tok = torch.multinomial(probs, num_samples=1)
            if eos_id is not None and (next_tok == eos_id).all().item():
                break
            input_ids = torch.cat([input_ids, next_tok], dim=1)
            # Kept separately: input_ids loses its oldest tokens once it passes max_seq_len
            new_tokens = torch.cat([new_tokens, next_tok], dim=1)
        return new_tokens
