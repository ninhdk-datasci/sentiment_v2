import argparse 
import json 
import os 
import threading 
from concurrent.futures import ThreadPoolExecutor, as_completed 
from pathlib import Path 
import pandas as pd 
from openai import AuthenticationError, NotFoundError, OpenAI 
from tqdm import tqdm 
from sentiment_analytics.prepare_data.labeling_common import LABEL2ID, append_jsonl, build_batch_prompt, load_jsonl 
from sentiment_analytics.config import parse_args 
from dotenv import load_dotenv 
import time 
load_dotenv() 

def classify_batch(client: OpenAI, model: str, batch: list[dict[str, str]]) -> list[dict]: 
    resp = client.chat.completions.create(
        model=model, 
        temperature=0, 
        response_format={
            "type": "json_object"
        }, 
        messages=[{
            "role": "user", 
            "content": build_batch_prompt(batch)
        }]
    )
    data = json.loads(resp.choices[0].message.content) 
    results = data.get("results", []) 

    text_by_id = {
        item["id"]: item["review"] for item in batch 
    }

    out = [] 
    for r in results: 
        rid = str(r.get("id", "")) 
        lbl_str = str(r.get("sentiment", "")).strip().lower() 
        if rid not in text_by_id or lbl_str not in LABEL2ID: 
            continue 
        out.append({
            "id": rid, 
            "text": text_by_id[rid], 
            "llm_label": LABEL2ID[lbl_str], 
            "llm_label_name": lbl_str, 
            "confidence": r.get("confidence"), 
            "reason": r.get("reason", "")
        })
    time.sleep(4.2) 
    return out  

def main(): 
    args = parse_args() 

    api_key = os.environ.get("GEMINI_API_KEY") 
    if not api_key: 
        raise SystemExit("Thieu bien moi truong GEMINI_API_KEY") 
    client = OpenAI(api_key=api_key, base_url=args.base_url) 
    try: 
        client.models.retrieve(args.model) 
    except (AuthenticationError, NotFoundError) as e: 
        raise SystemExit(f"Dung ngay: sai API key hoac ten model ({args.model}): {e}") 

    df = pd.read_csv(args.input_csv).dropna(subset=[args.text_col]).reset_index(drop=True) 
    out_path = Path(args.output_jsonl) 
    done = load_jsonl(out_path) 

    todo = [] 
    for idx, row in df.iterrows(): 
        rid = str(row[args.id_col]) if args.id_col else str(idx)
        if rid not in done: 
            todo.append({
                "id": rid, 
                "review": str(row[args.text_col])
            })
    batches = [todo[i:i+args.batch_size] for i in range(0, len(todo), args.batch_size)]
    print(f"Tong: {len(df)} | Da xong: {len(done)} | Can chay: {len(todo)} ({len(batches)} batches)")
    lock = threading.Lock() 

    with ThreadPoolExecutor(max_workers=args.num_workers) as ex: 
        futures = [ex.submit(classify_batch, client, args.model, b) for b in batches] 
        for fut in tqdm(as_completed(futures), total=len(futures)): 
            try: 
                rows = fut.result() 
                with lock: 
                    for row in rows: 
                        append_jsonl(out_path, row) 
            except (AuthenticationError, NotFoundError) as e: 
                ex.shutdown(wait=False, cancel_futures=True) 
                raise SystemExit(f"Dung khan cap do loi API / Model: {e}") 
            except Exception as e: 
                tqdm.write(f"[WARN] Batch loi: {e}") 

if __name__ == "__main__": 
    main() 


