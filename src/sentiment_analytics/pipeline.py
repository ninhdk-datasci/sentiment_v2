"""Điều phối toàn bộ quy trình: chuẩn bị -> (resume) -> train -> báo cáo."""
from __future__ import annotations
 
import json
from pathlib import Path
 
import mlflow
from transformers import (AutoModelForSequenceClassification, AutoTokenizer, EarlyStoppingCallback,
                          set_seed)
 
from . import reporting, tracking
from .callbacks import GracefulStopCallback, MLflowMetricsCallback
from .config import ID2LABEL, LABEL2ID, NUM_LABELS
from .dataset import build_data, class_weights
from .metrics import compute_metrics, preprocess_logits
from .resume import prepare_resume
from .trainer import WeightedTrainer, build_training_args, steps_per_epoch
 
 
def run(args):
    out_dir = Path(args.output_dir)
    resume_path = prepare_resume(args, out_dir)   # kiểm tra checkpoint cũ trước khi tốn thời gian chuẩn bị
    set_seed(args.seed)
 
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    data = build_data(args, tokenizer)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name, num_labels=NUM_LABELS, id2label=ID2LABEL, label2id=LABEL2ID)
 
    cw = class_weights(data.label_counts("train", args.label_col), args.class_weight)
    training_args = build_training_args(args, len(data.train_ds))
    stop_cb = GracefulStopCallback()
    callbacks = [MLflowMetricsCallback(), stop_cb]
    if args.patience > 0:
        callbacks.append(EarlyStoppingCallback(early_stopping_patience=args.patience,
                                               early_stopping_threshold=args.min_delta))
 
    trainer = WeightedTrainer(
        model=model, args=training_args,
        train_dataset=data.train_ds, eval_dataset=data.val_ds,
        data_collator=data.collator, processing_class=tokenizer,
        compute_metrics=compute_metrics, preprocess_logits_for_metrics=preprocess_logits,
        callbacks=callbacks, class_weights=cw,
    )
 
    spe = steps_per_epoch(len(data.train_ds), args)
    tracking.start_run(args, out_dir, data, {
        "steps_per_epoch": spe, "total_steps": spe * args.epochs,
        "class_weights": json.dumps([round(float(w), 4) for w in cw]),
        "n_params_M": round(sum(p.numel() for p in model.parameters()) / 1e6, 1),
    }, resuming=resume_path is not None)
 
    try:
        trainer.train(resume_from_checkpoint=resume_path)
        if stop_cb.requested:
            tracking.end_run("KILLED", "interrupted")
            print(f"[!] Saved checkpoint (step {trainer.state.global_step}) in {out_dir}. "
                  f"Rerun with --resume để train tiếp.")
            return
        reporting.finalize(args, trainer, data, out_dir)
        tracking.end_run("FINISHED", "completed")
    except BaseException:
        if mlflow.active_run():
            tracking.end_run("FAILED", "failed")
        raise
 