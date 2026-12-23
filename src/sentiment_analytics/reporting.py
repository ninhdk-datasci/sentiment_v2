"""Sau huấn luyện: đánh giá best model trên val/test, log báo cáo + artifacts lên MLflow, xuất model."""
from __future__ import annotations
 
import json
from pathlib import Path
 
import matplotlib.pyplot as plt
import mlflow
import pandas as pd
from sklearn.metrics import classification_report
 
from sentiment_analytics.config import ID2LABEL, LABEL_IDS
from sentiment_analytics.metrics import confusion_fig, curves_fig
from sentiment_analytics.resume import find_valid_checkpoint
 
 
def _strip(metrics: dict, prefix: str) -> dict:
    skip = ("runtime", "samples_per_second", "steps_per_second")
    return {k[len(prefix) + 1:]: float(v) for k, v in metrics.items()
            if k.startswith(prefix + "_") and isinstance(v, (int, float)) and not any(n in k for n in skip)}
 
 
def finalize(args, trainer, data, out_dir: Path):
    """Gọi khi trainer.train() đã xong; lúc này model trong bộ nhớ đã là best (load_best_model_at_end)."""
    st = trainer.state
    gs = st.global_step
    early = gs < st.max_steps
    if early:
        mlflow.set_tag("early_stopped", "true")
        print(f"[early stop] Stop at step {gs}/{st.max_steps}.")
    print(f"Best checkpoint: {st.best_model_checkpoint} (val macro_f1={st.best_metric})")
 
    val = trainer.predict(data.val_ds, metric_key_prefix="best_val")
    test = trainer.predict(data.test_ds, metric_key_prefix="test")
    val_m, test_m = _strip(val.metrics, "best_val"), _strip(test.metrics, "test")
    mlflow.log_metrics({f"best_val/{k}": v for k, v in val_m.items()}, step=gs)
    mlflow.log_metrics({f"test/{k}": v for k, v in test_m.items()}, step=gs)
 
    names = [ID2LABEL[i] for i in LABEL_IDS]
    for split, out in {"val": val, "test": test}.items():
        yt, yp = out.label_ids, out.predictions
        mlflow.log_text(classification_report(yt, yp, labels=LABEL_IDS, target_names=names,
                                              digits=4, zero_division=0),
                        f"reports/{split}_classification_report.txt")
        fig = confusion_fig(yt, yp, f"Confusion matrix ({split}, best model)")
        mlflow.log_figure(fig, f"reports/{split}_confusion_matrix.png")
        plt.close(fig)
    fig = curves_fig(st.log_history)
    if fig is not None:
        mlflow.log_figure(fig, "reports/training_curves.png")
        plt.close(fig)
 
    pred_df = data.test_df.copy()
    pred_df["pred"] = test.predictions
    pred_df["correct"] = pred_df[args.label_col] == pred_df["pred"]
    pred_df.to_csv(out_dir / "test_predictions.csv", index=False)
    pd.DataFrame(st.log_history).to_csv(out_dir / "history.csv", index=False)
    mlflow.log_artifact(str(out_dir / "test_predictions.csv"), "reports")
    mlflow.log_artifact(str(out_dir / "history.csv"), "reports")
 
    # Xuất best model dạng HuggingFace (kèm tokenizer) -> load lại bằng from_pretrained
    export_dir = out_dir / "best_model"
    trainer.save_model(str(export_dir))
    mlflow.log_artifacts(str(export_dir), "best_model")
 
    summary = {
        "best_checkpoint": st.best_model_checkpoint, "best_val_macro_f1": st.best_metric,
        "last_checkpoint": find_valid_checkpoint(out_dir),
        "total_steps_run": gs, "max_steps": st.max_steps, "early_stopped": early, "test": test_m,
    }
    mlflow.log_dict(summary, "summary.json")
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\nTEST: acc={test_m['acc']:.4f} macro_f1={test_m['macro_f1']:.4f} "
          f"f1(neg/neu/pos)={test_m['f1_negative']:.3f}/{test_m['f1_neutral']:.3f}/{test_m['f1_positive']:.3f}")
    print(f"Model tốt nhất: {export_dir}")
 