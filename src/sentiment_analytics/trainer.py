import math 
import torch 
import torch.nn.functional as F 
from transformers import Trainer, TrainingArguments 


class WeightedTrainer(Trainer): 

    def __init__(self, *args, class_weights=None, **kwargs): 
        super().__init__(*args, **kwargs) 
        self.class_weights = None if class_weights is None else torch.as_tensor(class_weights, dtype=torch.float) 
        self.model_accepts_loss_kwargs = False

    def compute_loss(self, model, inputs, return_outputs = False, num_items_in_batch = None):
        labels = inputs["labels"] 
        outputs = model(**{k: v for k, v in inputs.items() if k != "labels"}) 
        logits = outputs.logits.float() 
        weight = None 
        if model.training and self.class_weights is not None: 
            weight = self.class_weights.to(logits.device) 
        loss = F.cross_entropy(logits, labels, weight=weight)   
        return (loss, outputs) if return_outputs else loss 

def steps_per_epoch(n_train: int, args) -> int: 
    return math.ceil(n_train / (args.batch_size * args.grad_accum)) 

def build_training_args(args, n_train: int) -> TrainingArguments:
    spe = steps_per_epoch(n_train, args)
    total = spe * args.epochs
    by_steps = args.eval_every_steps > 0
    strategy = "steps" if by_steps else "epoch"
    cuda = torch.cuda.is_available()
    bf16 = cuda and not args.no_amp and torch.cuda.is_bf16_supported()
    fp16 = cuda and not args.no_amp and not bf16
 
    extra = {}
    if by_steps:   # eval_steps và save_steps phải khớp nhau khi dùng load_best_model_at_end
        extra = dict(eval_steps=args.eval_every_steps, save_steps=args.eval_every_steps)
 
    return TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.eval_batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        lr_scheduler_type="linear",
        warmup_steps=int(args.warmup_ratio * total),   # số nguyên: chạy được trên cả transformers 4.x và 5.x
        max_grad_norm=args.grad_clip,
        bf16=bf16, fp16=fp16,
        eval_strategy=strategy, save_strategy=strategy, **extra,
        logging_steps=args.log_every_steps,
        save_total_limit=args.save_total_limit,   # giữ best + checkpoint mới nhất để resume
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        report_to="none",                         # MLflow do callback riêng đảm nhiệm
        seed=args.seed, data_seed=args.seed,
        dataloader_num_workers=args.num_workers,
        remove_unused_columns=False,
    )











