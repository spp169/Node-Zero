import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=128)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("An allocated CUDA GPU is required.")

    root = Path(os.environ["SCRATCH"]) / "node-zero"
    model_dir = root / "models/finbert"
    input_path = (
        root / "data/processed/multimodal/alignment_timestamped.json"
    )
    output_dir = root / "data/processed/multimodal"
    output_dir.mkdir(parents=True, exist_ok=True)

    with input_path.open(encoding="utf-8") as f:
        records = json.load(f)

    articles = {}

    for record in records:
        for article in record["headlines"]:
            key = json.dumps(
                [record["ticker"], article["id"]],
                ensure_ascii=False,
            )
            title = article["title"]

            if key in articles and articles[key] != title:
                raise ValueError("Conflicting titles for article ID")

            articles[key] = title

    keys = sorted(articles)
    titles = [articles[key] for key in keys]

    print("Unique articles:", len(keys), flush=True)

    tokenizer = AutoTokenizer.from_pretrained(
        model_dir, local_files_only=True
    )
    model = AutoModel.from_pretrained(
        model_dir,
        local_files_only=True,
        use_safetensors=True,
    ).cuda().eval()

    print("GPU:", torch.cuda.get_device_name(0), flush=True)
    print("Embedding dimension:", model.config.hidden_size, flush=True)

    batches = []

    with torch.inference_mode():
        for start in range(0, len(titles), args.batch_size):
            batch = titles[start:start + args.batch_size]

            tokens = tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=args.max_length,
                return_tensors="pt",
            )
            tokens = {
                name: value.cuda()
                for name, value in tokens.items()
            }

            output = model(**tokens)

            # Last-layer [CLS] representation, not sentiment probabilities.
            embeddings = output.last_hidden_state[:, 0, :]
            batches.append(embeddings.float().cpu().numpy())

            if (start // args.batch_size + 1) % 50 == 0:
                print(
                    f"Encoded {min(start + args.batch_size, len(titles)):,}"
                    f" / {len(titles):,}",
                    flush=True,
                )

    matrix = np.concatenate(batches, axis=0)

    assert matrix.shape == (len(keys), model.config.hidden_size)
    assert np.isfinite(matrix).all()

    npz_path = output_dir / "finbert_embeddings.npz"
    keys_path = output_dir / "finbert_article_keys.json"

    np.savez_compressed(
        npz_path,
        embeddings=matrix,
    )

    with keys_path.open("w", encoding="utf-8") as f:
        json.dump(keys, f, ensure_ascii=False)

    print("Saved embeddings:", npz_path, flush=True)
    print("Saved article keys:", keys_path, flush=True)
    print("Shape:", matrix.shape, flush=True)
    print("FinBERT encoding completed", flush=True)


if __name__ == "__main__":
    main()
