
import matplotlib
 
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support)
 
from sentiment_analytics.config import ID2LABEL, LABEL_IDS
 
 
def preprocess_logits(logits, labels):
    """Rút gọn logits -> id lớp ngay trên GPU, đỡ tốn RAM khi gom dự đoán toàn bộ tập eval."""
    if isinstance(logits, tuple):
        logits = logits[0]
    return logits.argmax(-1)
 
 
def classification_metrics(y_true, y_pred) -> dict:
    prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, labels=LABEL_IDS, zero_division=0)
    m = {
        "acc": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(np.mean(f1)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
    }
    for i, name in ID2LABEL.items():
        m[f"f1_{name}"], m[f"precision_{name}"], m[f"recall_{name}"] = float(f1[i]), float(prec[i]), float(rec[i])
    return m
 
 
def compute_metrics(eval_pred) -> dict:
    preds, labels = eval_pred.predictions, eval_pred.label_ids
    return classification_metrics(np.asarray(labels), np.asarray(preds))
 
 
def confusion_fig(y_true, y_pred, title):
    cm = confusion_matrix(y_true, y_pred, labels=LABEL_IDS)
    cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    names = [ID2LABEL[i] for i in LABEL_IDS]
    ax.set_xticks(range(3), names)
    ax.set_yticks(range(3), names)
    ax.set_xlabel("Dự đoán")
    ax.set_ylabel("Thực tế")
    ax.set_title(title)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{cm[i, j]}\n({cmn[i, j]:.0%})", ha="center", va="center",
                    color="white" if cmn[i, j] > 0.5 else "black", fontsize=9)
    fig.tight_layout()
    return fig
 
 
def curves_fig(log_history):
    """Vẽ từ trainer.state.log_history: train loss theo step, val loss / macro-F1 / acc theo lần eval."""
    train = [(h["step"], h["loss"]) for h in log_history if "loss" in h and "eval_loss" not in h]
    ev = [h for h in log_history if "eval_loss" in h]
    if not train and not ev:
        return None
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    if train:
        ax[0].plot(*zip(*train), label="train loss", alpha=0.8)
    if ev:
        ax[0].plot([h["step"] for h in ev], [h["eval_loss"] for h in ev], marker="o", label="val loss")
        ax[1].plot([h["step"] for h in ev], [h["eval_macro_f1"] for h in ev], marker="o", label="val macro-F1")
        ax[1].plot([h["step"] for h in ev], [h["eval_acc"] for h in ev], marker="o", label="val accuracy")
    ax[0].set_xlabel("step"); ax[0].set_title("Loss"); ax[0].legend()
    ax[1].set_xlabel("step"); ax[1].set_title("Metric"); ax[1].legend()
    fig.tight_layout()
    return fig
 