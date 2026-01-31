import argparse
import json
import os
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    set_seed,
)
from datasets import Dataset


def _project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _read_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "text" not in df.columns or "label" not in df.columns:
        raise ValueError(f"{path} must contain columns: text, label")
    df["text"] = df["text"].astype(str)
    df["label"] = df["label"].astype(int)
    return df


def _compute_metrics(eval_pred) -> Dict[str, float]:
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)

    acc = float(accuracy_score(labels, preds))
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, preds, average="binary", pos_label=1, zero_division=0
    )
    return {
        "accuracy": float(acc),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune a BERT-like model for sentiment analysis.")

    parser.add_argument(
        "--model-name",
        default=os.getenv("MODEL_NAME", "distilbert-base-uncased"),
        help="HF model id (default from MODEL_NAME env or distilbert-base-uncased)",
    )
    parser.add_argument(
        "--train-csv",
        default=str(_project_root() / "data" / "processed" / "train.csv"),
        help="Path to processed train.csv",
    )
    parser.add_argument(
        "--test-csv",
        default=str(_project_root() / "data" / "processed" / "test.csv"),
        help="Path to processed test.csv",
    )

    parser.add_argument("--max-length", type=int, default=int(os.getenv("MAX_LENGTH", "256")))
    parser.add_argument("--batch-size", type=int, default=int(os.getenv("BATCH_SIZE", "8")))
    parser.add_argument("--num-epochs", type=int, default=int(os.getenv("NUM_EPOCHS", "1")))
    parser.add_argument("--learning-rate", type=float, default=float(os.getenv("LEARNING_RATE", "2e-5")))
    parser.add_argument("--seed", type=int, default=int(os.getenv("SEED", "42")))

    parser.add_argument(
        "--model-output-dir",
        default=str(_project_root() / "model_output"),
        help="Directory to save fine-tuned model artifacts",
    )
    parser.add_argument(
        "--results-dir",
        default=str(_project_root() / "results"),
        help="Directory to write metrics.json and run_summary.json",
    )
    parser.add_argument(
        "--work-dir",
        default=str(_project_root() / "results" / "hf_runs"),
        help="Directory for HF training logs/temp outputs",
    )
    args = parser.parse_args()

    set_seed(args.seed)

    train_path = Path(args.train_csv)
    test_path = Path(args.test_csv)
    model_output_dir = Path(args.model_output_dir)
    results_dir = Path(args.results_dir)
    work_dir = Path(args.work_dir)

    results_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    model_output_dir.mkdir(parents=True, exist_ok=True)

    train_df = _read_csv(train_path)
    test_df = _read_csv(test_path)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_name, num_labels=2)

    train_ds = Dataset.from_pandas(train_df[["text", "label"]], preserve_index=False)
    test_ds = Dataset.from_pandas(test_df[["text", "label"]], preserve_index=False)

    def tokenize_fn(batch):
        return tokenizer(batch["text"], truncation=True, max_length=args.max_length)

    train_ds = train_ds.map(tokenize_fn, batched=True, remove_columns=["text"])
    test_ds = test_ds.map(tokenize_fn, batched=True, remove_columns=["text"])

    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    training_args = TrainingArguments(
        output_dir=str(work_dir),
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        num_train_epochs=args.num_epochs,
        evaluation_strategy="epoch",
        save_strategy="no",
        logging_strategy="steps",
        logging_steps=50,
        report_to=[],
        seed=args.seed,
        disable_tqdm=False,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=test_ds,
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=_compute_metrics,
    )

    trainer.train()
    eval_metrics = trainer.evaluate()

    # `trainer.evaluate()` returns many keys; we only persist the required ones.
    required_metrics = {
        "accuracy": float(eval_metrics.get("eval_accuracy", 0.0)),
        "precision": float(eval_metrics.get("eval_precision", 0.0)),
        "recall": float(eval_metrics.get("eval_recall", 0.0)),
        "f1_score": float(eval_metrics.get("eval_f1_score", 0.0)),
    }

    (results_dir / "metrics.json").write_text(json.dumps(required_metrics, indent=2), encoding="utf-8")

    run_summary = {
        "hyperparameters": {
            "model_name": str(args.model_name),
            "learning_rate": float(args.learning_rate),
            "batch_size": int(args.batch_size),
            "num_epochs": int(args.num_epochs),
        },
        "final_metrics": {
            "accuracy": float(required_metrics["accuracy"]),
            "f1_score": float(required_metrics["f1_score"]),
        },
    }
    (results_dir / "run_summary.json").write_text(json.dumps(run_summary, indent=2), encoding="utf-8")

    # Persist artifacts for the API
    tokenizer.save_pretrained(model_output_dir)
    # Ensure we produce pytorch_model.bin (not only safetensors), per checklist.
    model.save_pretrained(model_output_dir, safe_serialization=False)

    print(f"Saved model artifacts -> {model_output_dir}")
    print(f"Saved metrics -> {results_dir / 'metrics.json'}")
    print(f"Saved run summary -> {results_dir / 'run_summary.json'}")


if __name__ == "__main__":
    main()
