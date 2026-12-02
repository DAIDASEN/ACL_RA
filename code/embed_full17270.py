"""Encode all 17,270 retained stories/plot texts with uhhlt/story-emb and intfloat/e5-mistral-7b-instruct."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODELS = ["uhhlt/story-emb", "intfloat/e5-mistral-7b-instruct"]
PINNED_REVISIONS = {
    "uhhlt/story-emb": "37059372843423c2c9bcb6abd7537d3164b6a772",
    "intfloat/e5-mistral-7b-instruct": "d62cc4417be0e3289c03dd459d1ef2d137e2554e",
}
PREFIXES = {
    "uhhlt/story-emb": "Retrieve stories with a similar narrative to the given story: ",
    "intfloat/e5-mistral-7b-instruct": "Instruct: Retrieve semantically similar text.\nQuery: ",
}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest-csv", type=Path, default=ROOT / "data/full17270/manifest.csv")
    p.add_argument("--plots-csv", type=Path, default=ROOT / "results/full17270/extraction_kimi_k3/plots.csv")
    p.add_argument("--model", action="append", choices=DEFAULT_MODELS)
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--max-length", type=int, default=4096)
    p.add_argument("--output", type=Path, default=ROOT / "results/full17270/embeddings")
    p.add_argument("--kinds", nargs="+", default=["plot_text", "original_text"], choices=["plot_text", "original_text"])
    a = p.parse_args()

    import numpy as np
    import torch
    from transformers import AutoModel, AutoTokenizer

    if a.device.startswith("cuda") and not torch.cuda.is_available():
        p.error("CUDA unavailable")

    manifest = list(csv.DictReader(a.manifest_csv.open(encoding="utf-8")))
    plots = list(csv.DictReader(a.plots_csv.open(encoding="utf-8")))
    if len(manifest) != len(plots):
        p.error(f"Count mismatch: manifest={len(manifest)} vs plots={len(plots)}")
    if any(m["story_id"] != r["story_id"] for m, r in zip(manifest, plots)):
        p.error("story_id order mismatch between manifest.csv and plots.csv")

    stories = [(ROOT / m["story_path"]).read_text(encoding="utf-8") for m in manifest]
    n_stories = len(manifest)

    for model_id in a.model or DEFAULT_MODELS:
        folder = a.output / model_id.replace("/", "__")
        folder.mkdir(parents=True, exist_ok=True)
        revision = PINNED_REVISIONS[model_id]
        pin = {"model": model_id, "resolved_revision": revision}
        (folder / "model_pin.json").write_text(json.dumps(pin, indent=2) + "\n", encoding="utf-8")

        dtype = torch.float32
        if a.device.startswith("cuda"):
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

        tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision, trust_remote_code=False)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "right"

        model = AutoModel.from_pretrained(model_id, revision=revision, torch_dtype=dtype, trust_remote_code=False)
        model.eval()
        model.to(a.device)

        prefix = PREFIXES[model_id]
        length_stats = {}
        kind_map = {
            "plot_text": [r["plot_text"] for r in plots],
            "original_text": stories,
        }
        for kind in a.kinds:
            out_npy = folder / f"{kind}.npy"
            if out_npy.exists():
                print(f"Skipping existing {out_npy}", flush=True)
                continue
            texts = [prefix + t for t in kind_map[kind]]
            lens = [len(tokenizer(t, truncation=False)["input_ids"]) for t in texts]
            if max(lens) > a.max_length:
                p.error(f"{model_id}/{kind}: max token length {max(lens)} exceeds {a.max_length}")
            length_stats[kind] = {"min": min(lens), "max": max(lens), "mean": round(sum(lens) / len(lens), 2)}

            vectors = []
            with torch.inference_mode():
                for start in range(0, n_stories, a.batch_size):
                    batch = tokenizer(texts[start : start + a.batch_size], padding=True, truncation=False, return_tensors="pt")
                    batch = {k: v.to(a.device) for k, v in batch.items()}
                    hidden = model(**batch).last_hidden_state
                    last = batch["attention_mask"].sum(dim=1) - 1
                    pooled = hidden[torch.arange(hidden.shape[0], device=hidden.device), last]
                    normalized = torch.nn.functional.normalize(pooled.float(), p=2, dim=1)
                    vectors.append(normalized.cpu().numpy())
                    if (start // a.batch_size) % 100 == 0:
                        print(f"[{model_id} {kind}] {min(start + a.batch_size, n_stories)}/{n_stories}", flush=True)

            emb = np.concatenate(vectors, axis=0)
            if emb.shape[0] != n_stories or not np.isfinite(emb).all():
                raise RuntimeError(f"Invalid vectors for {model_id}/{kind}")
            np.save(out_npy, emb)
            print(f"Saved {out_npy} shape={emb.shape}", flush=True)

        (folder / "ids.json").write_text(
            json.dumps([{"story_id": r["story_id"], "model": r["model"], "country": r["country"], "genre": r["genre"], "wording": r["wording"]} for r in plots], indent=2),
            encoding="utf-8",
        )
        versions = {n: importlib.metadata.version(n) for n in ["torch", "transformers", "huggingface-hub", "numpy"]}
        meta = {
            **pin,
            "n_stories": n_stories,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "prefix": prefix,
            "pooling": "last non-padding token",
            "padding_side": "right",
            "normalization": "L2",
            "max_length": a.max_length,
            "length_stats": length_stats,
            "device": a.device,
            "dtype": str(dtype),
            "versions": versions,
            "plots_sha256": hashlib.sha256(a.plots_csv.read_bytes()).hexdigest(),
        }
        (folder / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        del model, tokenizer
        if a.device.startswith("cuda"):
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
