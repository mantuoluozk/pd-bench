"""Realistic natural-text /v1/chat/completions payload builder with exact tokenizer calibration."""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple

from .config import WorkloadConfig

# Coherent English prose corpus so prompts reflect realistic token distributions (never random garbage IDs).
_PROSE_UNITS = [
    "The distributed inference engine schedules prefill and decode stages across dedicated compute nodes to minimize latency under heavy traffic.",
    "Careful memory planning prevents key-value cache eviction while sustaining high effective batch size during long-context generation.",
    "Operators monitor time to first token, time per output token, queue depth, and cache hit ratios to size cluster capacity accurately.",
    "Consistent prefix reuse lowers redundant computation across shared system instructions, repository context, and multi-turn documents.",
    "High-bandwidth interconnects transfer layer activations reliably between prefill workers and decode pools without stalling active batches.",
    "Benchmark measurements should verify actual server concurrency, steady-state throughput, and output length fidelity before sizing production.",
]


def _load_tokenizer(path: str) -> Any:
    try:
        from transformers import AutoTokenizer  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "transformers is required when tokenizer_path is set. Install via: pip install -e '.[tokenizer]'"
        ) from exc
    return AutoTokenizer.from_pretrained(path, trust_remote_code=True)


def _load_dataset_rows(path: str) -> List[Dict[str, Any]]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"dataset_path not found: {p}")
    rows: List[Dict[str, Any]] = []
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            if isinstance(item, dict):
                rows.append(item)
    if not rows:
        raise ValueError(f"dataset_path is empty: {p}")
    return rows


def _template_overheads(tokenizer: Any) -> Tuple[int, int]:
    """Measure (pre_overhead, post_overhead) chat-template wrapper tokens separately."""
    try:
        marker = "PDBENCH_MARKER_XYZ"
        full_ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": marker}],
            tokenize=True,
            add_generation_prompt=True,
        )
        if isinstance(full_ids, dict):
            full_ids = full_ids.get("input_ids", [])
        full_ids = list(full_ids)
        raw_ids = list(tokenizer.encode(marker, add_special_tokens=False))
        # Find exact subsequence position of marker tokens inside rendered template
        m_len = len(raw_ids)
        if m_len > 0:
            for i in range(0, len(full_ids) - m_len + 1):
                if full_ids[i : i + m_len] == raw_ids:
                    return i, max(0, len(full_ids) - (i + m_len))
        return max(0, len(full_ids) - m_len), 0
    except Exception:
        return 0, 0


def _make_prose_text(tokenizer: Any, target_tokens: int, offset_seed: int = 0) -> str:
    """Build coherent natural prose of ~target_tokens with fast coarse+fine trimming (never crashes on BPE seams)."""
    if target_tokens <= 0:
        return ""
    if tokenizer is None:
        # Lightweight word fallback for unit tests only (allow_fake_prompt=True).
        words = []
        for i in range(target_tokens):
            words.append(f"word{(offset_seed + i) % 997}")
        return " ".join(words)

    unit_count = len(_PROSE_UNITS)
    rotated = [_PROSE_UNITS[(offset_seed + i) % unit_count] for i in range(unit_count)]
    block = " ".join(rotated)
    block_ids = tokenizer.encode(block, add_special_tokens=False)
    b_len = max(1, len(block_ids))
    reps = (target_tokens // b_len) + 2
    candidate_text = " ".join([block] * reps)
    ids = tokenizer.encode(candidate_text, add_special_tokens=False)
    if len(ids) > target_tokens:
        ids = ids[:target_tokens]
    text = tokenizer.decode(ids, skip_special_tokens=True)

    # One quick fine-tune pass so token count stays exact (no infinite loops, no ValueError).
    cur = len(tokenizer.encode(text, add_special_tokens=False))
    if cur < target_tokens:
        pad = " token" * (target_tokens - cur)
        text += pad
        enc = tokenizer.encode(text, add_special_tokens=False)
        if len(enc) > target_tokens:
            text = tokenizer.decode(enc[:target_tokens], skip_special_tokens=True)
    elif cur > target_tokens:
        enc = tokenizer.encode(text, add_special_tokens=False)
        text = tokenizer.decode(enc[:target_tokens], skip_special_tokens=True)
    return text


class PayloadBuilder:
    """Builds realistic `/v1/chat/completions` payloads with exact page-aligned shared prefix.

    - Shared prefix is coherent natural prose calibrated once against `tokenizer_path`.
    - Each request appends a unique tag + natural suffix so requests never collide in radix cache.
    - Avoids brittle offset-mapping loops with fast coarse-plus-fine token trimming.
    """

    def __init__(self, workload: WorkloadConfig, role: str) -> None:
        self.workload = workload
        self.role = role
        self.input_len = workload.input_len
        self.output_len = workload.output_len_for(role)
        self.dataset_rows: Optional[List[Dict[str, Any]]] = None

        if workload.dataset_path:
            self.dataset_rows = _load_dataset_rows(workload.dataset_path)
            self.prefix_len = 0
            self.target_hit_rate = workload.target_hit_rate(role)
            self.effective_hit_rate = 0.0
            self._tokenizer = None
            self._overhead = 0
            self._shared_prefix_text = ""
            self._suffix_base_cache: Dict[int, str] = {}
            return

        self._tokenizer = _load_tokenizer(workload.tokenizer_path) if workload.tokenizer_path else None
        self._pre_overhead, self._post_overhead = (
            _template_overheads(self._tokenizer) if self._tokenizer is not None else (0, 0)
        )
        self._overhead = self._pre_overhead + self._post_overhead
        self.prefix_len = workload.aligned_prefix_len(role)
        self.target_hit_rate = workload.target_hit_rate(role)
        self.effective_hit_rate = self.prefix_len / self.input_len if self.input_len > 0 else 0.0

        # Align `pre_overhead + prefix_tokens` to an exact multiple of page_size so zero KV pages are lost.
        content_prefix_target = max(0, self.prefix_len - self._pre_overhead) if self.prefix_len > 0 else 0
        self._shared_prefix_text = (
            _make_prose_text(self._tokenizer, content_prefix_target, offset_seed=workload.seed)
            if content_prefix_target > 0
            else ""
        )
        # Pre-generate a reusable tail body of exact length minus measured request tag header.
        self._run_salt = f"{int(time.time() * 1000) % 10000:04d}"
        self._suffix_total_target = max(1, self.input_len - self._overhead - content_prefix_target)
        sample_tag = "\n\nRequest #0000-000000. " if self._shared_prefix_text else "Request #0000-000000. "
        if self._tokenizer is not None:
            measured_tag = len(self._tokenizer.encode(sample_tag, add_special_tokens=False))
        else:
            measured_tag = 4
        self._tag_budget = min(measured_tag, max(0, self._suffix_total_target - 1))
        self._tail_body_cache: List[str] = [
            _make_prose_text(
                self._tokenizer,
                max(1, self._suffix_total_target - self._tag_budget),
                offset_seed=workload.seed + 101 + k * 3,
            )
            for k in range(4)
        ]

    def expected_lengths(self, req_index: int) -> Tuple[int, int]:
        if self.dataset_rows is not None:
            row = self.dataset_rows[req_index % len(self.dataset_rows)]
            in_len = int(row.get("input_len", 0))
            out_len = 1 if self.role == "p" else int(row.get("output_len", self.output_len))
            return in_len, out_len
        return self.input_len, self.output_len

    def calibrate_effective_hit_rate(self, actual_prompt_tokens: int) -> Optional[str]:
        """Re-calibrate effective_hit_rate against server-reported prompt_tokens (handles chat-template overhead)."""
        if self.dataset_rows is not None or self.prefix_len <= 0 or actual_prompt_tokens <= self.prefix_len:
            return None
        new_rate = self.prefix_len / float(actual_prompt_tokens)
        old_rate = self.effective_hit_rate
        if abs(new_rate - old_rate) > 0.005:
            self.effective_hit_rate = new_rate
            delta = actual_prompt_tokens - self.input_len
            return (
                f"[{self.role.upper()}] calibrated effective target_cache_hit "
                f"{old_rate:.4f} -> {new_rate:.4f} (prefix={self.prefix_len} / server_prompt={actual_prompt_tokens}, "
                f"template_delta={delta:+d} tok)"
            )
        return None

    def warmup_payload(self, model_id: Optional[str] = None) -> Dict[str, Any]:
        if self.dataset_rows is not None:
            return self.build(0, model_id=model_id)
        if self._shared_prefix_text:
            content = self._shared_prefix_text
        else:
            warm_len = max(512, self.workload.page_size * 2)
            content = _make_prose_text(self._tokenizer, warm_len, offset_seed=self.workload.seed)
        return {
            "model": model_id or self.workload.model or "",
            "messages": [{"role": "user", "content": content}],
            "max_tokens": 1,
            "temperature": 0.0,
            "ignore_eos": True,
            "stream": True,
            "stream_options": {"include_usage": True},
        }

    def build(self, req_index: int, model_id: Optional[str] = None) -> Dict[str, Any]:
        if self.dataset_rows is not None:
            row = self.dataset_rows[req_index % len(self.dataset_rows)]
            out_len = 1 if self.role == "p" else int(row.get("output_len", self.output_len))
            msgs = row.get("messages") or [{"role": "user", "content": str(row.get("prompt", ""))}]
            return {
                "model": model_id or self.workload.model or "",
                "messages": msgs,
                "max_tokens": out_len,
                "temperature": 0.0,
                "ignore_eos": self.workload.ignore_eos,
                "stream": True,
                "stream_options": {"include_usage": True},
            }

        tag = f"Request #{self._run_salt}-{req_index:06d}. "
        tail = self._tail_body_cache[req_index % len(self._tail_body_cache)]
        if self._shared_prefix_text:
            content = f"{self._shared_prefix_text}\n\n{tag}{tail}"
        else:
            content = f"{tag}{tail}"
        return {
            "model": model_id or self.workload.model or "",
            "messages": [{"role": "user", "content": content}],
            "max_tokens": self.output_len,
            "temperature": 0.0,
            "ignore_eos": self.workload.ignore_eos,
            "stream": True,
            "stream_options": {"include_usage": True},
        }

    def alignment_warning(self) -> Optional[str]:
        if self.dataset_rows is not None or self.target_hit_rate <= 0.0:
            return None
        diff = abs(self.effective_hit_rate - self.target_hit_rate)
        if diff > 1e-4:
            return (
                f"[{self.role.upper()}] page_size={self.workload.page_size} aligned prefix "
                f"to {self.prefix_len}/{self.input_len} tokens (effective={self.effective_hit_rate:.4f} "
                f"vs requested={self.target_hit_rate:.4f})."
            )
        return None
