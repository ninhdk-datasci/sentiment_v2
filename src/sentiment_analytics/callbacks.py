import signal 
import torch 
import mlflow 
from transformers import TrainerCallback 

NOISE = ("runtime", "samples_per_second", "steps_per_second", "total_flos") 

class MLflowMetricsCallback(TrainerCallback): 
    def on_log(self, args, state, control, logs=None, **kwargs):
        # Trainer callback hook, called whenever the Trainer logs metrics
        # (for example, after every logging_steps interval or during evaluation).

        # Only the main process (rank 0) should log to MLflow
        # to prevent duplicate entries in distributed training.
        # If the logs are empty or None, do nothing.
        if not state.is_world_process_zero or not logs:
            return
        # Dictionary containing the metrics to send to MLflow.
        metrics = {}
        for k, v in logs.items():
            # Skip the metric if:
            # 1. v is a boolean (because bool is a subclass of int but is not a real numeric metric)
            # 2. v is not an int or float (for example, a string, list, tensor, etc.)
            # 3. the key contains one of the strings in NOISE (unwanted or irrelevant metrics)
            if isinstance(v, bool) or not isinstance(v, (int, float)) or any(n in k for n in NOISE):
                continue
            # Rename the key with a clear prefix:
            # - If the key starts with "eval_" (a validation metric set by the Trainer),
            #   remove the "eval_" prefix (5 characters) and add "val/"
            # - Otherwise (a training metric), add "train/"
            # Finally, convert it to a float so MLflow receives the correct type.
            metrics[("val/" + k[5:]) if k.startswith("eval_") else ("train/" + k)] = float(v)

        # If at least one valid metric exists, log it to MLflow
        # using the current global_step as the x-axis value.
        if metrics:
            mlflow.log_metrics(metrics, step=state.global_step)      

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        # Callback hook fired after Trainer.evaluate().
        # Only the main process (rank 0) writes to MLflow to avoid duplicate logs.
        if state.is_world_process_zero:
            # Overwrite "history.json" on every evaluation so the full training
            # history survives even if the process crashes between saves.
            mlflow.log_dict(state.log_history, "history.json")  # ghi đè mỗi lần eval -> sập vẫn còn lịch sử
 
    def on_save(self, args, state, control, **kwargs):
        # Callback hook fired after Trainer saves a checkpoint.
        # Only log on rank 0, and only if a best metric has already been recorded.
        if state.is_world_process_zero and state.best_metric is not None:
            mlflow.log_metrics({"val/best_macro_f1": float(state.best_metric)}, step=state.global_step)

class GracefulStopCallback(TrainerCallback):
    """Handle Ctrl-C / SIGTERM -> save a checkpoint at the end of the current
    step and then stop (the default Trainer does not do this)."""
 
    def __init__(self):
        self.requested = False     # Flag indicating that a stop signal has been received
        self._old = {}   # Store previous signal handlers so they can be restored after training
 
    def _handler(self, signum, frame):
        if self.requested:   # If a signal was already received (second press) -> exit immediately
            raise KeyboardInterrupt
        self.requested = True # Mark that a graceful stop has been requeste
        # Inform the user that training will stop after the current step
        print(f"\n[!] Received signal {signum}: saving a checkpoint after the current step, then exiting...", flush=True)

    
    def on_train_begin(self, args, state, control, **kwargs):
        # Register the handler for SIGINT (Ctrl-C) and SIGTERM
        for sig in (signal.SIGINT, signal.SIGTERM):
            self._old[sig] = signal.signal(sig, self._handler)
 
    def on_step_end(self, args, state, control, **kwargs):
        # If a stop was requested, ask the Trainer to save a checkpoint and stop
        if self.requested:
            control.should_save = True
            control.should_training_stop = True
    # Restore the previous signal handlers after training ends
    def on_train_end(self, args, state, control, **kwargs):
        for sig, h in self._old.items():
            signal.signal(sig, h)







