"""Build an equal-weight daily rank ensemble from prediction CSVs."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--inputs", nargs="+", required=True)
    p.add_argument("--output", required=True)
    args = p.parse_args()

    keys = ["asof_date", "ticker"]
    frames = []

    for i, filename in enumerate(args.inputs):
        df = pd.read_csv(filename)
        assert set(keys + ["predicted_1d_log_return"]).issubset(df.columns)
        assert not df.duplicated(keys).any()
        assert np.isfinite(df["predicted_1d_log_return"]).all()

        df = df[keys + ["predicted_1d_log_return"]].copy()
        df[f"rank_{i}"] = df.groupby("asof_date")[
            "predicted_1d_log_return"
        ].rank(pct=True, method="average")

        frames.append(df[keys + [f"rank_{i}"]])

    result = frames[0]

    for frame in frames[1:]:
        result = result.merge(
            frame, on=keys, how="outer",
            validate="one_to_one", indicator=True
        )
        assert result["_merge"].eq("both").all(), \
            "Prediction universe differs between models"
        result.drop(columns="_merge", inplace=True)

    rank_cols = [f"rank_{i}" for i in range(len(frames))]
    result["predicted_1d_log_return"] = result[rank_cols].mean(axis=1)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)

    result[keys + ["predicted_1d_log_return"]].sort_values(keys).to_csv(
        out, index=False
    )

    print(f"Saved {len(result):,} ensemble rankings to {out}")
    print("Scores are percentile ranks, NOT calibrated log returns.")

if __name__ == "__main__":
    main()
