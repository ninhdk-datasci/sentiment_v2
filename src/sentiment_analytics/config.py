import argparse
import os
 
ID2LABEL = {0: "negative", 1: "neutral", 2: "positive"}
LABEL2ID = {v: k for k, v in ID2LABEL.items()}
LABEL_IDS = sorted(ID2LABEL)
NUM_LABELS = len(ID2LABEL)
 
# Đổi các tham số này giữa lúc resume sẽ làm sai kết quả -> chặn lại
RESUME_STRICT_KEYS = [
    "model_name", "max_len", "batch_size", "grad_accum", "lr", "epochs", "seed",
    "val_size", "warmup_ratio", "keep_duplicates", "train_csv", "max_train_samples",
    "class_weight",
]
 
USAGE = """
First run:
    python train.py --train_csv train.csv --test_csv test.csv --output_dir runs/phobert_v1
 
If interrupted or an error occurs, rerun the same command with --resume:
    python train.py --train_csv train.csv --test_csv test.csv --output_dir runs/phobert_v1 --resume
 
View results:
    mlflow ui --backend-store-uri sqlite:///mlflow.db
"""

def parse_args(argv=None) -> argparse.Namespace: 
    p = argparse.ArgumentParser(
        description="Fine-tune a 3-class sentiment classifier (Tiki) using the Hugging Face Trainer, MLflow, and checkpointing/resume.",
        epilog=USAGE, formatter_class=argparse.RawDescriptionHelpFormatter
    )

    p.add_argument("--train_csv", default="train.csv")
    p.add_argument("--test_csv", default="test.csv")
    p.add_argument("--val_csv", default=None)
    p.add_argument("--text_col", default="review")
    p.add_argument("--label_col", default="target")
    p.add_argument("--val_size", type=float, default=0.1, help="Proportion of the training data to split into the validation set.")
    p.add_argument("--keep_duplicates", action="store_true",
                   help="Keep duplicate rows in the training data (default: remove them to prevent validation data leakage)")
    p.add_argument("--max_train_samples", type=int, default=0, help="0 = use all samples; >0 = limit the dataset for a quick test run")
    p.add_argument("--max_test_samples", type=int, default=0)
    p.add_argument("--cache_dir", default=".cache/tokenized",
                   help="Cache directory for tokenization results (leave empty to disable).")
    # Mô hình / tối ưu
    p.add_argument("--model_name", default="vinai/phobert-base-v2")
    p.add_argument("--max_len", type=int, default=128)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--grad_accum", type=int, default=1, help="Number of micro-batches accumulated before one model update")
    p.add_argument("--eval_batch_size", type=int, default=128)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--warmup_ratio", type=float, default=0.06)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--class_weight", choices=["none", "sqrt", "balanced"], default="sqrt",
                   help="Class weights for the loss to compensate for label imbalance.")
    p.add_argument("--no_amp", action="store_true", help="turn off mixed precision")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num_workers", type=int, default=2)
    # Đánh giá / checkpoint / early stopping
    p.add_argument("--eval_every_steps", type=int, default=0,
                   help="0 = evaluate and save the final checkpoint at the end of each epoch; >0 = every N optimizer steps")
    p.add_argument("--log_every_steps", type=int, default=50)
    p.add_argument("--save_total_limit", type=int, default=2,
                   help="Number of checkpoints retained on disk (always includes the best and most recent checkpoint, with a minimum of 2).")
    p.add_argument("--patience", type=int, default=3, help="Number of evaluations without improvement before stopping; 0 = disabled.")
    p.add_argument("--min_delta", type=float, default=1e-4)
    p.add_argument("--output_dir", default="runs/phobert_v1")
    p.add_argument("--resume", action="store_true",
                   help="If a checkpoint exists in output_dir, resume training; otherwise, start training from scratch.")
    # MLflow
    p.add_argument("--mlflow_uri", default=os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    p.add_argument("--experiment", default="tiki-sentiment")
    p.add_argument("--run_name", default=None)

    # LLM assign labels 
    p.add_argument("--input_csv", required=False) 
    p.add_argument("--output_jsonl", default="data/llm_labels.jsonl") 
    p.add_argument("--id_col", default=None) 
    p.add_argument("--model", default="gemini-3.5-flash-lite")
    p.add_argument("--base_url", default=os.environ.get("https://generativelanguage.googleapis.com/v1beta/openai/"))  

    # prepare data 
    p.add_argument("--llm_jsonl", default="data/llm_labels.jsonl")
    p.add_argument("--human_jsonl", default="data/human_labels.jsonl") 

    
    return p.parse_args(argv)















