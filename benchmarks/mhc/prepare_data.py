"""Stream a small slice of FineWeb-Edu sample-10BT and tokenize it with the GPT-2 BPE.

Only the requested parquet row groups are fetched (HTTP range reads), so the download
is roughly 3 MB per row group (~1M GPT-2 tokens each).

Output (under --out):
  train.bin, eval.bin   uint16 token ids, documents separated by <|endoftext|>
  data_manifest.json    dataset repo, revision, shard, row groups, token counts, sha256
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np

REPO = "HuggingFaceFW/fineweb-edu"
REVISION = "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9"  # pinned Hub commit
SHARD = "sample/10BT/000_00000.parquet"
EOT = 50256  # GPT-2 <|endoftext|>


def tokenize_row_groups(pf, groups, tok):
    ids = []
    for g in groups:
        texts = pf.read_row_group(g, columns=["text"]).column("text").to_pylist()
        for enc in tok.encode_batch(texts):
            ids.extend(enc.ids)
            ids.append(EOT)
        print(f"  row group {g}: total tokens so far {len(ids):,}", flush=True)
    arr = np.asarray(ids, dtype=np.uint16)
    return arr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--train-groups", type=int, default=40, help="row groups 0..N-1 for training")
    ap.add_argument("--eval-group", type=int, default=725, help="held-out row group (last in shard)")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem
    from tokenizers import Tokenizer

    tok = Tokenizer.from_pretrained("openai-community/gpt2")
    fs = HfFileSystem()
    path = f"datasets/{REPO}@{REVISION}/{SHARD}"
    pf = pq.ParquetFile(fs.open(path, "rb", block_size=16 * 2**20))

    meta = {"dataset": REPO, "config": "sample-10BT", "revision": REVISION, "license": "ODC-By 1.0",
            "shard": SHARD, "tokenizer": "openai-community/gpt2 (GPT-2 BPE, MIT license)", "files": {}}
    for name, groups in [("eval", [args.eval_group]), ("train", list(range(args.train_groups)))]:
        print(f"{name}: row groups {groups[0]}..{groups[-1]}", flush=True)
        arr = tokenize_row_groups(pf, groups, tok)
        f = out / f"{name}.bin"
        arr.tofile(f)
        meta["files"][f.name] = {"row_groups": groups, "tokens": int(arr.size),
                                 "sha256": hashlib.sha256(f.read_bytes()).hexdigest()}
    (out / "data_manifest.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    main()
