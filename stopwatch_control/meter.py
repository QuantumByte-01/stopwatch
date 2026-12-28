"""Client-side 16-token block LCP prefix-cache billing meter & break-even rule."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

from stopwatch_control.schema import RedirectMode


@dataclass(frozen=True)
class PriceVector:
    """Per-token USD pricing for three-stream prompt-cached billing."""
    w_write: float   # uncached / cache-write input rate ($/tok)
    c_read: float    # cached prefix read rate ($/tok)
    p_output: float  # output token rate ($/tok)

    @classmethod
    def from_per_mtok(
        cls,
        base_in: float,
        write_mult: float,
        read_mult: float,
        out_per_mtok: float,
    ) -> "PriceVector":
        return cls(
            w_write=(base_in * write_mult) / 1e6,
            c_read=(base_in * read_mult) / 1e6,
            p_output=out_per_mtok / 1e6,
        )


MODEL_PRICE_CATALOG: Dict[str, PriceVector] = {
    "claude-sonnet-4.6": PriceVector.from_per_mtok(3.00, 1.25, 0.10, 15.00),
    "claude-sonnet-5.5": PriceVector.from_per_mtok(2.00, 1.25, 0.05, 10.00),
    "claude-opus-5.5": PriceVector.from_per_mtok(4.00, 1.25, 0.05, 20.00),
    "claude-haiku-5.5": PriceVector.from_per_mtok(0.10, 1.25, 0.10, 0.50),
    "gpt-6.2-sol": PriceVector.from_per_mtok(2.00, 1.25, 0.05, 10.00),
    "qwen3-coder-30b-a3b": PriceVector.from_per_mtok(0.20, 1.00, 0.10, 0.60),
    "default": PriceVector.from_per_mtok(2.00, 1.25, 0.10, 10.00),
}


def resolve_price_vector(model_or_vec: str | PriceVector = "default") -> PriceVector:
    if isinstance(model_or_vec, PriceVector):
        return model_or_vec
    key = model_or_vec.lower().strip()
    for name, pv in MODEL_PRICE_CATALOG.items():
        if name in key:
            return pv
    return MODEL_PRICE_CATALOG["default"]


class OwnCacheTokenMeter:
    """Deterministic per-run 16-token block LCP cache meter (immune to vLLM cached_tokens=0)."""

    def __init__(self, price: str | PriceVector = "default", block_size: int = 16) -> None:
        self.price = resolve_price_vector(price)
        self.block_size = block_size
        self._seen_prefixes: set[Tuple[str, ...]] = set()
        self.total_write_tok = 0
        self.total_read_tok = 0
        self.total_out_tok = 0
        self.total_usd = 0.0

    def _block_hashes(self, token_ids: Sequence[int]) -> List[str]:
        n_blocks = len(token_ids) // self.block_size
        out: List[str] = []
        for b in range(n_blocks):
            chunk = token_ids[b * self.block_size : (b + 1) * self.block_size]
            out.append(hashlib.blake2b(repr(tuple(chunk)).encode("utf-8"), digest_size=8).hexdigest())
        return out

    @staticmethod
    def tokenize_approx(text: str) -> List[int]:
        """Fast deterministic whitespace/punctuation token proxy when exact tokenizer is absent."""
        return [hash(tok) & 0x7FFFFFFF for tok in text.split()]

    def record_turn(self, prompt_tokens: Sequence[int], output_tokens: int) -> Tuple[int, int, float]:
        """Record one turn and return (uncached_write_tok, cached_read_tok, step_usd)."""
        blocks = self._block_hashes(prompt_tokens)
        lcp_blocks = 0
        prefix: List[str] = []
        for h in blocks:
            prefix.append(h)
            key = tuple(prefix)
            if key in self._seen_prefixes:
                lcp_blocks += 1
            else:
                self._seen_prefixes.add(key)

        p_len = len(prompt_tokens)
        cached_read = min(p_len, lcp_blocks * self.block_size)
        uncached_write = p_len - cached_read
        step_usd = (
            self.price.w_write * uncached_write
            + self.price.c_read * cached_read
            + self.price.p_output * output_tokens
        )
        self.total_write_tok += uncached_write
        self.total_read_tok += cached_read
        self.total_out_tok += output_tokens
        self.total_usd += step_usd
        return uncached_write, cached_read, step_usd

    def choose_redirect_mode(
        self,
        delta_l_rem: int,
        l_suffix: int,
        l_summary: int,
        est_rem_turns: float,
        extra_step_usd: float = 0.0,
        context_util_frac: float = 0.0,
    ) -> RedirectMode:
        """Enforce Prefix-Cache Break-Even Inequality (never mid-prefix deletion)."""
        if context_util_frac >= 0.85:
            return RedirectMode.CACHED_BASE_OVERLAY
        saved_usd = delta_l_rem * self.price.c_read * est_rem_turns
        rebuild_usd = self.price.w_write * (l_suffix + l_summary) + extra_step_usd
        if saved_usd > rebuild_usd:
            return RedirectMode.CACHED_BASE_OVERLAY
        return RedirectMode.APPEND_TAIL
