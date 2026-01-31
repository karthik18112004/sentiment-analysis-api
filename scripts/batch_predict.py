import argparse
import os
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def _load_model(model_dir: Path, device: str):
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    model.eval()

    if device == "cuda" and torch.cuda.is_available():
        model.to("cuda")
        actual_device = "cuda"
    else:
        model.to("cpu")
        actual_device = "cpu"

    return tokenizer, model, actual_device


def _predict_one(tokenizer, model, device: str, text: str, max_length: int):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_length)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        logits = model(**inputs).logits[0]
        probs = torch.softmax(logits, dim=-1).detach().cpu().numpy()
    pred_idx = int(probs.argmax())
    sentiment = "negative" if pred_idx == 0 else "positive"
    confidence = float(probs[pred_idx])
    return sentiment, confidence


def main() -> None:
    parser = argparse.ArgumentParser(description="Run batch sentiment predictions on a CSV file.")
    parser.add_argument("--input-file", required=True, help="Input CSV with a 'text' column")
    parser.add_argument("--output-file", required=True, help="Output CSV path")
    parser.add_argument(
        "--model-dir",
        default=os.getenv("MODEL_PATH", str(Path(__file__).resolve().parents[1] / "model_output")),
        help="Directory containing fine-tuned model artifacts",
    )
    parser.add_argument("--device", default=os.getenv("DEVICE", "cpu"), choices=["cpu", "cuda"])
    parser.add_argument("--max-length", type=int, default=int(os.getenv("MAX_LENGTH", "256")))
    args = parser.parse_args()

    in_path = Path(args.input_file)
    out_path = Path(args.output_file)
    model_dir = Path(args.model_dir)

    if not in_path.exists():
        raise FileNotFoundError(f"Input file not found: {in_path}")
    if not model_dir.exists():
        raise FileNotFoundError(f"Model directory not found: {model_dir}")

    df = pd.read_csv(in_path)
    if "text" not in df.columns:
        raise ValueError("Input CSV must have a 'text' column")

    tokenizer, model, actual_device = _load_model(model_dir, args.device)

    preds = []
    confs = []
    for text in df["text"].astype(str).tolist():
        sentiment, confidence = _predict_one(tokenizer, model, actual_device, text, args.max_length)
        preds.append(sentiment)
        confs.append(confidence)

    out_df = df.copy()
    out_df["predicted_sentiment"] = preds
    out_df["confidence"] = confs

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False)
    print(f"Wrote predictions -> {out_path}")


if __name__ == "__main__":
    main()
