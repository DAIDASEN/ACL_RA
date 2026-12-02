"""Encode the calibration1728 (1,712) stories/plot texts with uhhlt/story-emb and intfloat/e5-mistral-7b-instruct.

Uses the exact same prefixes, right-padding, last-token pooling, and L2 normalization
as code/embed_coding96.py.
"""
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
    p.add_argument("--input-jsonl", type=Path, default=ROOT / "data/calibration1728/input_stories.jsonl")
    p.add_argument("--plots-csv", type=Path, default=ROOT / "results/calibration1728/extraction_kimi_k3/plots.csv")
    p.add_argument("--model", action="append", choices=DEFAULT_MODELS)
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-length", type=int, default=4096)
    p.add_argument("--output", type=Path, default=ROOT / "results/calibration1728/embeddings")
    a = p.parse_args()

    import numpy as np
    import torch
    from transformers import AutoModel, AutoTokenizer

    if a.device.startswith("cuda") and not torch.cuda.is_available():
        p.error("CUDA unavailable; select --device cpu explicitly")

    stories = [json.loads(s) for s in a.input_jsonl.read_text(encoding="utf-8").splitlines() if s.strip()]
    plots = list(csv.DictReader(a.plots_csv.open(encoding="utf-8")))
    if len(stories) != len(plots):
        p.error(f"Count mismatch: input_stories={len(stories)} vs plots={len(plots)}")
    if any(s["code"] != r["code"] or s["story_id"] != r["story_id"] for s, r in zip(stories, plots)):
        p.error("Order/ID mismatch between input_stories.jsonl and plots.csv")

    n_stories = len(stories)
    for model_id in a.model or DEFAULT_MODELS:
        folder = a.output / model_id.replace("/", "__")
        folder.mkdir(parents=True, exist_ok=True)
        if (folder / "manifest.json").exists():
            print(f"Skipping {folder}: manifest.json already exists")
            continue

        revision = PINNED_REVISIONS[model_id]
        pin = {"model": model_id, "resolved_revision": revision, "requested_revision": "main"}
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
        for kind, values in [
            ("plot_text", [r["plot_text"] for r in plots]),
            ("original_text", [s["story"] for s in stories]),
        ]:
            texts = [prefix + t for t in values]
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

            embeddings = np.concatenate(vectors, axis=0)
            if embeddings.shape[0] != n_stories or not np.isfinite(embeddings).all():
                raise RuntimeError(f"Invalid vectors for {model_id}/{kind}")
            if not np.allclose(np.linalg.norm(embeddings, axis=1), 1.0, atol=1e-5):
                raise RuntimeError(f"Normalization failed for {model_id}/{kind}")
            np.save(folder / f"{kind}.npy", embeddings)
            print(f"Saved {folder / (kind + '.npy')} shape={embeddings.shape}", flush=True)

        (folder / "ids.json").write_text(
            json.dumps([{"code": s["code"], "story_id": s["story_id"]} for s in stories], indent=2) + "\n",
            encoding="utf-8",
        )
        versions = {n: importlib.metadata.version(n) for n in ["torch", "transformers", "huggingface-hub", "numpy"]}
        metadata = dict(
            **pin,
            created_at=datetime.now(timezone.utc).isoformat(),
            story_count=n_stories,
            dimension=int(embeddings.shape[1]),
            prefix=prefix,
            pooling="last non-padding token",
            padding_side="right",
            normalization="L2",
            max_length=a.max_length,
            truncated_inputs=0,
            token_length_stats=length_stats,
            device=a.device,
            dtype=str(dtype),
            versions=versions,
            plots_sha256=hashlib.sha256(a.plots_csv.read_bytes()).hexdigest(),
            input_stories_sha256=hashlib.sha256(a.input_jsonl.read_bytes()).hexdigest(),
            no_human_comparison_or_study_effects_computed=True,
        )
        (folder / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        del model, tokenizer
        if a.device.startswith("cuda"):
            torch.cuda.empty_cache()
        print("Completed", folder, flush=True)


if __name__ == "__main__":
    main()
