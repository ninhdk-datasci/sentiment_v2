import json 
from pathlib import Path 
from typing import Any 

LABELS = {
    0: "negative", 
    1: "neutral", 
    2: "positive"
}

LABEL2ID = {
    v: k for k, v in LABELS.items()
}

PROMPT_PATH = Path(__file__).resolve().parent / "prompt.txt" 
PROMPT_TEMPLATE = PROMPT_PATH.read_text(encoding="utf-8")

def build_batch_prompt(items: list[dict[str, str]]) -> str: 
    payload = json.dumps(items, ensure_ascii=False) 
    return PROMPT_TEMPLATE.replace("{reviews_json}", payload) 

def load_jsonl(path: Path) -> dict[str, dict[str, Any]]: 
    records: dict[str, dict[str, Any]] = {} 

    if not path.exists(): return records 
    with path.open("r", encoding="utf-8") as f: 
        for line in f: 
            line = line.strip() 
            if not line: continue 
            row = json.loads(line) 
            records[str(row["id"])] = row 
    return records 

def append_jsonl(path: Path, row: dict[str, Any]) -> None: 
    path.parent.mkdir(parents=True, exist_ok=True) 
    with path.open("a", encoding="utf-8") as f: 
        f.write(json.dumps(row, ensure_ascii=False) + "\n") 
