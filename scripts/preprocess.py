import argparse
import re
from pathlib import Path

import pandas as pd
from datasets import load_dataset


def _clean_text(text: str) -> str:
    if text is None:
        return ""
    text = str(text)
    # Remove simple HTML tags and line breaks
    text = re.sub(r"<br\s*/?>", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"<[^>]+>", " ", text)
    # Remove URLs
    text = re.sub(r"(https?://\S+|www\.\S+)", " ", text)
    # Collapse whitespace
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _to_df(ds_split) -> pd.DataFrame:
    df = pd.DataFrame({"text": ds_split["text"], "label": ds_split["label"]})
    df["text"] = df["text"].map(_clean_text)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess sentiment dataset into CSV files.")
    parser.add_argument("--dataset-name", default="imdb", help="Hugging Face datasets name (default: imdb)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed used for shuffling/subsampling")
    parser.add_argument("--max-train-samples", type=int, default=0, help="Optional cap on train samples (0 = no cap)")
    parser.add_argument("--max-test-samples", type=int, default=0, help="Optional cap on test samples (0 = no cap)")
    parser.add_argument(
        "--out-dir",
        default=str(Path(__file__).resolve().parents[1] / "data" / "processed"),
        help="Output directory for train.csv and test.csv",
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    dataset = load_dataset(args.dataset_name)
    train_df = _to_df(dataset["train"])
    test_df = _to_df(dataset["test"])

    # Shuffle for better subsampling
    train_df = train_df.sample(frac=1.0, random_state=args.seed).reset_index(drop=True)
    test_df = test_df.sample(frac=1.0, random_state=args.seed).reset_index(drop=True)

    if args.max_train_samples and args.max_train_samples > 0:
        train_df = train_df.head(args.max_train_samples)
    if args.max_test_samples and args.max_test_samples > 0:
        test_df = test_df.head(args.max_test_samples)

    train_path = out_dir / "train.csv"
    test_path = out_dir / "test.csv"
    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)

    print(f"Wrote {len(train_df)} rows -> {train_path}")
    print(f"Wrote {len(test_df)} rows -> {test_path}")


if __name__ == "__main__":
    main()
