"""Mở / nối lại MLflow run và log thông tin ban đầu."""
from __future__ import annotations
 
import json
from pathlib import Path
 
import mlflow
 
from sentiment_analytics.config import ID2LABEL
 
 
def start_run(args, out_dir: Path, data, extra_params: dict, resuming: bool):
    """Resume từ checkpoint -> nối lại đúng run cũ (id lưu trong output_dir); ngược lại tạo run mới."""
    mlflow.set_tracking_uri(args.mlflow_uri)
    mlflow.set_experiment(args.experiment)
    id_file = out_dir / "mlflow_run_id.txt"
 
    if resuming and id_file.exists():
        run_id = id_file.read_text().strip()
        mlflow.start_run(run_id=run_id)
        mlflow.set_tag("resumed", "true")
        print(f"MLflow run (resume): {run_id}  ({args.mlflow_uri})")
        return
 
    mlflow.start_run(run_name=args.run_name)
    run_id = mlflow.active_run().info.run_id
    id_file.write_text(run_id)
    mlflow.log_params({f"cfg.{k}": ("" if v is None else v) for k, v in vars(args).items()})
    mlflow.log_params({
        "n_train": len(data.train_ds), "n_val": len(data.val_ds), "n_test": len(data.test_ds),
        "n_duplicates_removed": data.n_dup_removed, **extra_params,
    })
    mlflow.log_dict(ID2LABEL, "label_map.json")
    mlflow.log_dict(vars(args), "config.json")
    mlflow.log_dict({s: data.label_counts(s, args.label_col) for s in ("train", "val", "test")},
                    "label_distribution.json")
    # Lưu mã nguồn của lần chạy này để tái lập
    pkg_dir = Path(__file__).resolve().parent
    for f in sorted(pkg_dir.glob("*.py")):
        mlflow.log_artifact(str(f), "code/sentiment_analytics")
    print(f"MLflow run: {run_id}  ({args.mlflow_uri})")
 
 
def end_run(status: str, tag: str):
    mlflow.set_tag("status", tag)
    mlflow.end_run(status=status)
 