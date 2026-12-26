from torch.utils.data import Dataset 
import hashlib
import time 
from pathlib import Path 
import numpy as np 
import pandas as pd 
import torch 
from sklearn.model_selection import train_test_split 
from torch.utils.data import DataLoader 
from dataclasses import dataclass
from sentiment_analytics.config import NUM_LABELS
import pickle
import re 

class TextDataset(Dataset): 
    def __init__(self, input_ids, labels): 
        self.input_ids = input_ids 
        self.labels = labels 

    def __len__(self): 
        return len(self.labels) 
 

    def __getitem__(self, idx): 
        return self.input_ids[idx], self.labels[idx] 


class Collator: 
    def __init__(self, pad_id: int): 
        self.pad_id = pad_id 

    def __call__(self, batch): 
        max_len = max(len(x) for x, _ in batch) 
        ids = torch.full((len(batch), max_len), self.pad_id, dtype=torch.long) 
        mask = torch.zeros((len(batch), max_len), dtype=torch.long) 
        for i, (seq, _) in enumerate(batch): 
            ids[i, :len(seq)] = torch.tensor(seq, dtype=torch.long) 
            mask[i, :len(seq)] = 1
        labels = torch.tensor([y for _, y in batch], dtype=torch.long) 
        return {
            "input_ids": ids, 
            "attention_mask": mask, 
            "labels": labels
        }

@dataclass 
class DataBundle: 
    train_ds: TextDataset 
    val_ds: TextDataset 
    test_ds: TextDataset 
    train_df: pd.DataFrame 
    val_df: pd.DataFrame
    test_df: pd.DataFrame 
    collator: Collator
    n_dup_removed: int 

    def label_counts(self, split: str, label_col: str) -> list: 
        df = {"train": self.train_df, "val": self.val_df, "test": self.test_df}[split] 
        return np.bincount(df[label_col].values, minlength=NUM_LABELS).tolist()

def encode(tokenizer, texts, max_len: int, model_name:str, cache_dir: str) -> list: 
    texts = list(texts) 
    path = None 
    if cache_dir: 
        key = hashlib.md5(f"{model_name}|{max_len}|".encode() + "\x00".join(texts).encode("utf-8")).hexdigest()
        path = Path(cache_dir) / f"{key}.pkl" 
        if path.exists(): 
            with open(path, "rb") as f: 
                return pickle.load(f) 
    ids = tokenizer(texts, truncation=True, max_length=max_len)["input_ids"] 
    if path is not None: 
        path.parent.mkdir(parents=True, exist_ok=True) 
        with open(path, "wb") as f: 
            pickle.dump(ids, f) 
    return ids 
def normalize_keep_emoji_punct(text: str) -> str:
    text = str(text).strip()
    # Tách khoảng trắng quanh dấu câu phổ biến để tokenizer không gộp vào từ
    text = re.sub(r"([!?.…,;:])", r" \1 ", text)
    return re.sub(r"\s+", " ", text).strip()

def build_data(args, tokenizer) -> DataBundle: 
    tc, lc = args.text_col, args.label_col
    tr_all = pd.read_csv(args.train_csv)[[tc, lc]].dropna()
    te_df = pd.read_csv(args.test_csv)[[tc, lc]].dropna()

    n_dup_removed = 0
    if not args.keep_duplicates:
        before = len(tr_all)
        tr_all = tr_all.drop_duplicates().reset_index(drop=True)
        n_dup_removed = before - len(tr_all)
    if args.max_train_samples > 0:
        tr_all = tr_all.sample(n=min(args.max_train_samples, len(tr_all)), random_state=args.seed)
    if args.max_test_samples > 0:
        te_df = te_df.sample(n=min(args.max_test_samples, len(te_df)), random_state=args.seed)

    if args.val_csv: 
        tr_df = tr_all 
        va_df = pd.read_csv(args.val_csv)[[tc, lc]].dropna()
    else: 
        tr_df, va_df = train_test_split(tr_all, test_size=args.val_size, random_state=args.seed, stratify=tr_all[lc])
    for d in (tr_df, va_df, te_df): 
        d[tc] = d[tc].apply(normalize_keep_emoji_punct) 
    tr_df, va_df, te_df = (d.reset_index(drop=True) for d in (tr_df, va_df, te_df))
    print(f"train={len(tr_df)} val={len(va_df)} test={len(te_df)} (removed {n_dup_removed} duplicated rows)") 

    t0 = time.time()
    make = lambda df: TextDataset(
        encode(tokenizer, df[tc], args.max_len, args.model_name, args.cache_dir), df[lc].tolist()
    )
    train_ds, val_ds, test_ds = make(tr_df), make(va_df), make(te_df)    
    print(f"Tokenize done at {time.time() - t0:.1f}s")
    return DataBundle(train_ds, val_ds, test_ds, tr_df, va_df, te_df, Collator(tokenizer.pad_token_id), n_dup_removed)

def class_weights(counts, mode: str) -> np.ndarray:
    counts = np.asarray(counts, dtype=float)
    if mode == "none":
        return np.ones(len(counts))
    w = counts.sum() / (len(counts) * counts)
    if mode == "sqrt":
        w = np.sqrt(w)
    return w / w.mean()


def epoch_batches(n: int, batch_size: int, seed: int, epoch: int):
    """Thứ tự shuffle xác định theo (seed, epoch) -> resume giữa epoch vẫn đúng thứ tự cũ."""
    perm = np.random.RandomState(seed + epoch).permutation(n)
    return [perm[i : i + batch_size].tolist() for i in range(0, n, batch_size)]
 
 
def make_eval_loader(ds, collator, args, pin: bool) -> DataLoader:
    return DataLoader(ds, batch_size=args.eval_batch_size, shuffle=False, collate_fn=collator,
                      num_workers=args.num_workers, pin_memory=pin)










