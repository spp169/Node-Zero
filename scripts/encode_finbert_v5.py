"""Encode the complete Node Zero news archive with local FinBERT.

Run on an allocated GPU, not on a login node.
Outputs restartable chunks with embeddings and sentiment probabilities.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--chunk-size", type=int, default=2048)
    ap.add_argument("--max-length", type=int, default=128)
    args = ap.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("FinBERT encoding requires an allocated GPU")

    output_dir = Path(args.out)
    output_dir.mkdir(parents=True, exist_ok=True)

    articles = {}
    with open(args.input, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            ticker = row["Stock_symbol"].strip().upper()
            title = row["Article_title"].strip()
            url = row["Url"].strip()
            date = row["Date"].strip()

            if not ticker or not title or not date:
                continue

            article_id = url or f"{date}|{title}"
            key = json.dumps([ticker, article_id], ensure_ascii=False)

            if key in articles and articles[key] != title:
                raise ValueError(f"Conflicting titles for {key}")

            articles[key] = title

    keys = sorted(articles)
    titles = [articles[k] for k in keys]

    print("Unique articles:", len(keys), flush=True)

    model_path = Path(args.model)
    model_file = model_path / "model.safetensors"
    if not model_file.exists():
        raise FileNotFoundError(model_file)

    # Include the checkpoint, tokenizer and inference configuration
    # in the cache identity to prevent accidental reuse across versions.
    digest = hashlib.sha256()
    for filename in (
        "model.safetensors", "config.json",
        "vocab.txt", "tokenizer_config.json",
    ):
        p = model_path / filename
        digest.update(filename.encode())
        digest.update(p.read_bytes())

    digest.update(str(args.max_length).encode())
    model_fingerprint = digest.hexdigest()

    tokenizer = AutoTokenizer.from_pretrained(
        model_path, local_files_only=True
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        model_path,
        local_files_only=True,
        use_safetensors=True,
    ).to("cuda").eval()

    if model.config.hidden_size != 768:
        raise ValueError("Unexpected embedding dimension")

    labels = {
        int(k): v.lower()
        for k, v in model.config.id2label.items()
    }
    expected = {"positive", "negative", "neutral"}
    if set(labels.values()) != expected:
        raise ValueError(f"Unexpected sentiment labels: {labels}")

    print("GPU:", torch.cuda.get_device_name(0), flush=True)
    print("Sentiment labels:", labels, flush=True)

    for start in range(0, len(keys), args.chunk_size):
        stop = min(start + args.chunk_size, len(keys))
        chunk_keys = keys[start:stop]
        chunk_titles = titles[start:stop]

        chunk_digest = hashlib.sha256(
            json.dumps(
                [model_fingerprint, chunk_keys, chunk_titles],
                ensure_ascii=False,
            ).encode("utf-8")
        ).hexdigest()

        target = output_dir / f"chunk_{start:07d}_{stop:07d}.npz"

        if target.exists():
            with np.load(target, allow_pickle=False) as z:
                valid = (
                    str(z["digest"].item()) == chunk_digest
                    and z["embeddings"].shape == (stop - start, 768)
                    and z["sentiment"].shape == (stop - start, 3)
                )
            if not valid:
                raise RuntimeError(f"Cache mismatch: {target}")
            print(f"Reusing {target.name}", flush=True)
            continue

        embeddings = []
        sentiment = []

        for i in range(0, len(chunk_titles), args.batch_size):
            batch = chunk_titles[i:i + args.batch_size]

            tokens = tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=args.max_length,
                return_tensors="pt",
            )
            tokens = {k: v.to("cuda") for k, v in tokens.items()}

            with torch.inference_mode():
                result = model(
                    **tokens,
                    output_hidden_states=True,
                    return_dict=True,
                )

                cls = result.hidden_states[-1][:, 0, :]
                probs = result.logits.softmax(dim=-1)

            embeddings.append(cls.float().cpu().numpy())
            sentiment.append(probs.float().cpu().numpy())

        embs = np.concatenate(embeddings, axis=0)
        probs = np.concatenate(sentiment, axis=0)

        if not np.isfinite(embs).all():
            raise RuntimeError("Nonfinite FinBERT embeddings")
        if not np.isfinite(probs).all():
            raise RuntimeError("Nonfinite sentiment probabilities")

        temp = output_dir / (target.name + ".tmp.npz")
        np.savez_compressed(
            temp,
            keys=np.asarray(chunk_keys),
            embeddings=embs,
            sentiment=probs,
            digest=np.asarray(chunk_digest),
        )
        os.replace(temp, target)

        print(
            f"Encoded {stop:,}/{len(keys):,} articles",
            flush=True,
        )

    manifest = {
        "article_count": len(keys),
        "embedding_dimension": 768,
        "sentiment_labels": labels,
        "model_fingerprint": model_fingerprint,
        "max_length": args.max_length,
        "chunk_size": args.chunk_size,
    }

    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2)
    )
    print("FINBERT V5 ENCODING COMPLETE", flush=True)


if __name__ == "__main__":
    main()
