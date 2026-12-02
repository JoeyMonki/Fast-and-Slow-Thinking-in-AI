"""
Fast, bandwidth-efficient bilingual dataset builder for Spectrum-Loop MoE:
- Chinese (45%): opencsg/Fineweb-Edu-Chinese-V2.1 (reuses cached local parquet shards or downloads small 8MB shards)
- English (30%): karpathy/fineweb-edu-100b-shuffle (HTTP Range streaming of exact row groups needed!)
- Math    (15%): HuggingFaceTB/finemath (HTTP Range streaming of exact row groups needed!)
- Fast/Slow Synth (10%): Bilingual controllable System-1 vs System-2 reasoning stream

Builds a shared 16384 Byte-Level BPE tokenizer, uint16 memmaps (train.bin + 4 strictly disjoint val splits),
and an 800-item bilingual Fast/Slow evaluation exam.
"""

from __future__ import annotations

import argparse
import io
import json
import random
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import Dict, Iterator, List, Tuple

import numpy as np
import pyarrow.parquet as pq
import requests
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from fastslow_synth import generate_eval_suite, generate_mixed_documents

ZH_REPO = "opencsg/Fineweb-Edu-Chinese-V2.1"
EN_REPO = "karpathy/fineweb-edu-100b-shuffle"
MATH_REPO = "HuggingFaceTB/finemath"


class HttpRangeFile(io.RawIOBase):
    """Seekable HTTP Range reader so PyArrow downloads only the footer + requested parquet row groups."""

    def __init__(self, url: str):
        self.sess = requests.Session()
        r = self.sess.head(url, allow_redirects=True, timeout=20)
        r.raise_for_status()
        self.url = r.url
        self.size = int(r.headers["Content-Length"])
        self.pos = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.size + offset
        return self.pos

    def read(self, n: int = -1) -> bytes:
        if n is None or n < 0:
            n = self.size - self.pos
        if self.pos >= self.size or n == 0:
            return b""
        end = min(self.size - 1, self.pos + n - 1)
        for attempt in range(3):
            try:
                r = self.sess.get(self.url, headers={"Range": f"bytes={self.pos}-{end}"}, timeout=45)
                r.raise_for_status()
                data = r.content
                self.pos += len(data)
                return data
            except Exception:
                if attempt == 2:
                    raise
        return b""


def _iter_local_parquet_texts(parquet_path: Path) -> Iterator[str]:
    pf = pq.ParquetFile(parquet_path)
    cols = pf.schema_arrow.names
    text_col = next((c for c in ("text", "content", "document") if c in cols), cols[0])
    for rg in range(pf.num_row_groups):
        table = pf.read_row_group(rg, columns=[text_col])
        for val in table.column(0).to_pylist():
            if not val:
                continue
            s = str(val).strip()
            if len(s) >= 40:
                yield s


def _collect_local_shards(shards: List[Path], target_chars: int) -> List[str]:
    docs: List[str] = []
    total = 0
    for sp in shards:
        for txt in _iter_local_parquet_texts(sp):
            docs.append(txt)
            total += len(txt)
            if total >= target_chars:
                return docs
    return docs


def _stream_remote_row_groups(
    url: str,
    train_target_chars: int,
    val_target_chars: int,
    max_workers: int = 4,
) -> Tuple[List[str], List[str]]:
    """
    Stream only the necessary row groups from a remote HuggingFace parquet file:
    - Train docs from the beginning row groups (0, 1, 2, ...)
    - Val docs from the last row groups (num_rg-1, num_rg-2, ...) so train & val are 100% disjoint!
    """
    probe = pq.ParquetFile(HttpRangeFile(url))
    n_rg = probe.num_row_groups
    cols = probe.schema_arrow.names
    text_col = next((c for c in ("text", "content", "document") if c in cols), cols[0])

    # Measure row group 0 to estimate how many row groups we need
    def fetch_rg(rg_idx: int) -> List[str]:
        pf = pq.ParquetFile(HttpRangeFile(url))
        tbl = pf.read_row_group(rg_idx, columns=[text_col])
        return [str(v).strip() for v in tbl.column(0).to_pylist() if v and len(str(v).strip()) >= 40]

    rg0 = fetch_rg(0)
    chars_per_rg = max(1, sum(len(s) for s in rg0))
    need_train_rgs = max(1, int(np.ceil(train_target_chars / chars_per_rg)))
    need_val_rgs = max(1, int(np.ceil(val_target_chars / chars_per_rg)))

    # Ensure strictly disjoint train & val row group indices
    val_indices = list(range(max(1, n_rg - need_val_rgs), n_rg))
    max_train_end = min(val_indices[0], need_train_rgs)
    train_indices = list(range(1, max_train_end))

    print(
        f"  [stream] {url.split('/')[-1]} | total_rgs={n_rg}, ~{chars_per_rg/1e6:.2f}M chars/rg "
        f"| fetching train rgs 0..{max_train_end-1} & val rgs {val_indices}",
        flush=True,
    )

    train_docs = list(rg0)
    val_docs: List[str] = []
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        fut_tr = [ex.submit(fetch_rg, i) for i in train_indices]
        fut_va = [ex.submit(fetch_rg, i) for i in val_indices]
        for f in fut_tr:
            train_docs.extend(f.result())
        for f in fut_va:
            val_docs.extend(f.result())

    return train_docs, val_docs


def _find_or_download_zh_shards(filenames: List[str], cache_dir: Path, max_workers: int = 4) -> List[Path]:
    def _dl(fn: str) -> Path:
        local = hf_hub_download(
            repo_id=ZH_REPO,
            filename=fn,
            repo_type="dataset",
            cache_dir=str(cache_dir),
        )
        return Path(local)

    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        return list(ex.map(_dl, filenames))


def train_bpe_tokenizer(sample_docs: List[str], vocab_size: int, out_path: Path) -> Tokenizer:
    print(f"[tokenizer] Training ByteLevel BPE vocab={vocab_size} on {len(sample_docs)} docs...", flush=True)
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=["<|endoftext|>", "<|pad|>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tok.train_from_iterator(sample_docs, trainer=trainer)
    tok.save(str(out_path))
    print(f"[tokenizer] Saved to {out_path} (actual vocab={tok.get_vocab_size()})", flush=True)
    return tok


def encode_docs_to_uint16(
    tok: Tokenizer,
    docs: List[str],
    eos_id: int,
    max_tokens: int,
    batch_size: int = 512,
) -> np.ndarray:
    chunks: List[np.ndarray] = []
    total = 0
    for i in range(0, len(docs), batch_size):
        batch = docs[i : i + batch_size]
        encs = tok.encode_batch(batch)
        flat: List[int] = []
        for enc in encs:
            flat.extend(enc.ids)
            flat.append(eos_id)
        arr = np.asarray(flat, dtype=np.uint16)
        if total + len(arr) >= max_tokens:
            need = max_tokens - total
            chunks.append(arr[:need])
            total += need
            break
        chunks.append(arr)
        total += len(arr)
    if not chunks:
        return np.zeros((0,), dtype=np.uint16)
    return np.concatenate(chunks)


def save_memmap(arr: np.ndarray, path: Path) -> None:
    mm = np.memmap(path, dtype=np.uint16, mode="w+", shape=(len(arr),))
    mm[:] = arr
    mm.flush()
    del mm


def main() -> None:
    p = argparse.ArgumentParser(description="Prepare bilingual Spectrum-Loop MoE dataset")
    p.add_argument("--out_dir", type=str, required=True)
    p.add_argument("--preset", choices=["quick", "stage1_120m", "stage1"], default="quick")
    p.add_argument("--vocab_size", type=int, default=16384)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--shared_cache_dir", type=str, default="", help="Optional shared HF cache dir to reuse downloaded shards")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.shared_cache_dir) if args.shared_cache_dir else (out_dir / "_hf_cache")
    cache_dir.mkdir(parents=True, exist_ok=True)

    if args.preset == "quick":
        # ~36M train tokens + 3M val tokens; streams only ~55MB over network!
        n_zh_train, n_en_train, n_math_train, n_synth_train = 16_000_000, 11_000_000, 5_500_000, 4_000_000
        n_val_zh, n_val_en, n_val_math, n_val_synth = 750_000, 750_000, 600_000, 600_000
        zh_train_shards = [f"4_5/{i:06d}.parquet" for i in range(8)]
        zh_val_shards = ["4_5/000008.parquet"]
        n_exam_each = 400
    elif args.preset == "stage1_120m":
        # 120M unique bilingual train tokens (strictly single-epoch for 100M-token Scaling runs!)
        n_zh_train, n_en_train, n_math_train, n_synth_train = 54_000_000, 36_000_000, 18_000_000, 12_000_000
        n_val_zh, n_val_en, n_val_math, n_val_synth = 1_500_000, 1_500_000, 1_200_000, 1_200_000
        zh_train_shards = [f"4_5/{i:06d}.parquet" for i in range(28)]
        zh_val_shards = ["4_5/000050.parquet", "4_5/000051.parquet"]
        n_exam_each = 600
    else:
        n_zh_train, n_en_train, n_math_train, n_synth_train = 135_000_000, 90_000_000, 45_000_000, 30_000_000
        n_val_zh, n_val_en, n_val_math, n_val_synth = 1_500_000, 1_500_000, 1_000_000, 1_000_000
        zh_train_shards = [f"4_5/{i:06d}.parquet" for i in range(55)]
        zh_val_shards = ["4_5/000099.parquet"]
        n_exam_each = 600

    print(f"=== Preparing bilingual dataset (preset={args.preset}) in {out_dir} ===", flush=True)
    zh_tr_paths = _find_or_download_zh_shards(zh_train_shards, cache_dir)
    zh_va_paths = _find_or_download_zh_shards(zh_val_shards, cache_dir)
    zh_tr_docs = _collect_local_shards(zh_tr_paths, int(n_zh_train * 2.1))
    zh_va_docs = _collect_local_shards(zh_va_paths, int(n_val_zh * 2.4))
    print(f"  [zh ready] train_docs={len(zh_tr_docs)} val_docs={len(zh_va_docs)}", flush=True)

    en_url = f"https://huggingface.co/datasets/{EN_REPO}/resolve/main/shard_00000.parquet"
    en_tr_docs, en_va_docs = _stream_remote_row_groups(
        en_url,
        train_target_chars=int(n_en_train * 4.5),
        val_target_chars=int(n_val_en * 4.8),
    )
    print(f"  [en ready] train_docs={len(en_tr_docs)} val_docs={len(en_va_docs)}", flush=True)

    math_url = f"https://huggingface.co/datasets/{MATH_REPO}/resolve/main/finemath-4plus/train-00000-of-00064.parquet"
    math_tr_docs, math_va_docs = _stream_remote_row_groups(
        math_url,
        train_target_chars=int(n_math_train * 4.2),
        val_target_chars=int(n_val_math * 4.5),
    )
    print(f"  [math ready] train_docs={len(math_tr_docs)} val_docs={len(math_va_docs)}", flush=True)

    n_synth_tr_docs = max(4000, n_synth_train // 110)
    n_synth_va_docs = max(1000, n_val_synth // 110)
    synth_tr_docs = list(generate_mixed_documents(n_synth_tr_docs, seed=args.seed + 11, items_per_doc=6))
    synth_va_docs = list(generate_mixed_documents(n_synth_va_docs, seed=args.seed + 9999, items_per_doc=6))
    print(f"  [synth ready] train_docs={len(synth_tr_docs)} val_docs={len(synth_va_docs)}", flush=True)

    tok_path = out_dir / "tokenizer.json"
    if tok_path.exists():
        print(f"[tokenizer] Loading existing {tok_path}", flush=True)
        tok = Tokenizer.from_file(str(tok_path))
    else:
        rng = random.Random(args.seed)
        tok_sample = (
            rng.sample(zh_tr_docs, min(8000, len(zh_tr_docs)))
            + rng.sample(en_tr_docs, min(6000, len(en_tr_docs)))
            + rng.sample(math_tr_docs, min(3000, len(math_tr_docs)))
            + rng.sample(synth_tr_docs, min(3000, len(synth_tr_docs)))
        )
        tok = train_bpe_tokenizer(tok_sample, args.vocab_size, tok_path)

    eos_id = tok.token_to_id("<|endoftext|>")
    assert eos_id is not None

    print("[encode] Encoding validation splits...", flush=True)
    val_zh_arr = encode_docs_to_uint16(tok, zh_va_docs, eos_id, n_val_zh)
    val_en_arr = encode_docs_to_uint16(tok, en_va_docs, eos_id, n_val_en)
    val_math_arr = encode_docs_to_uint16(tok, math_va_docs, eos_id, n_val_math)
    val_synth_arr = encode_docs_to_uint16(tok, synth_va_docs, eos_id, n_val_synth)

    save_memmap(val_zh_arr, out_dir / "val_zh.bin")
    save_memmap(val_en_arr, out_dir / "val_en.bin")
    save_memmap(val_math_arr, out_dir / "val_math.bin")
    save_memmap(val_synth_arr, out_dir / "val_fastslow.bin")

    print("[encode] Encoding training splits...", flush=True)
    tr_zh_arr = encode_docs_to_uint16(tok, zh_tr_docs, eos_id, n_zh_train)
    tr_en_arr = encode_docs_to_uint16(tok, en_tr_docs, eos_id, n_en_train)
    tr_math_arr = encode_docs_to_uint16(tok, math_tr_docs, eos_id, n_math_train)
    tr_synth_arr = encode_docs_to_uint16(tok, synth_tr_docs, eos_id, n_synth_train)

    block_len = 1024
    blocks: List[np.ndarray] = []
    for arr in (tr_zh_arr, tr_en_arr, tr_math_arr, tr_synth_arr):
        n_blk = len(arr) // block_len
        if n_blk > 0:
            blocks.append(arr[: n_blk * block_len].reshape(n_blk, block_len))
    all_blocks = np.concatenate(blocks, axis=0)
    rng_np = np.random.default_rng(args.seed)
    perm = rng_np.permutation(len(all_blocks))
    train_arr = all_blocks[perm].reshape(-1)
    save_memmap(train_arr, out_dir / "train.bin")

    exam_items = generate_eval_suite(n_fast=n_exam_each, n_slow=n_exam_each, seed=20261201)
    with open(out_dir / "eval_exam.json", "w", encoding="utf-8") as f:
        json.dump([asdict(it) for it in exam_items], f, indent=2, ensure_ascii=False)

    meta: Dict[str, object] = {
        "preset": args.preset,
        "vocab_size": tok.get_vocab_size(),
        "eos_id": eos_id,
        "train_tokens": {
            "total": int(len(train_arr)),
            "zh": int(len(tr_zh_arr)),
            "en": int(len(tr_en_arr)),
            "math": int(len(tr_math_arr)),
            "fastslow_synth": int(len(tr_synth_arr)),
        },
        "val_tokens": {
            "val_zh": int(len(val_zh_arr)),
            "val_en": int(len(val_en_arr)),
            "val_math": int(len(val_math_arr)),
            "val_fastslow": int(len(val_synth_arr)),
        },
        "sources": {
            "zh": ZH_REPO,
            "en": EN_REPO,
            "math": MATH_REPO,
        },
    }
    with open(out_dir / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    print("=== Data preparation complete ===", flush=True)
    print(json.dumps(meta, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
