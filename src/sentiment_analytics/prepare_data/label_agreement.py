import argparse 
from pathlib import Path 
from sklearn.metrics import classification_report, cohen_kappa_score, confusion_matrix 
from sentiment_analytics.config import parse_args 
from sentiment_analytics.prepare_data.labeling_common import LABELS, load_jsonl 

def main(): 
    args = parse_args() 

    llm = load_jsonl(Path(args.llm_jsonl)) 
    human = load_jsonl(Path(args.human_jsonl)) 

    common_ids = sorted(set(llm) & set(human)) 

    if not common_ids: 
        raise SystemExit("No common sample between LLM and HUMAN") 

    y_human = [human[i]["human_label"] for i in common_ids] 
    y_llm = [llm[i]["llm_label"] for i in common_ids]

    kappa = cohen_kappa_score(y_human, y_llm) 
    print(f"So mau doi chung: {len(common_ids)}") 
    print(f"Cohen's Kappa: {kappa:.4f}")
    print("Confusion Matrix (hang = Human, cot = LLM):")
    print(confusion_matrix(y_human, y_llm, labels=[0,1,2]))
    print("Classification report:")
    print(classification_report(y_human, y_llm, target_names=[LABELS[i] for i in (0,1,2)], digits=4)) 


if __name__ == "__main__":
    main()