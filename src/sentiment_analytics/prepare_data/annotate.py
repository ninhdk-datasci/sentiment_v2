from __future__ import annotations

from pathlib import Path
import random
import streamlit as st

from sentiment_analytics.prepare_data.labeling_common import LABELS, append_jsonl, load_jsonl

LLM_JSONL = Path("data/llm_labels.jsonl")
HUMAN_JSONL = Path("data/human_labels.jsonl")

st.set_page_config(page_title="Gán nhãn đối chứng", layout="centered")
st.title("Gán nhãn cảm xúc đối chứng (ẩn nhãn LLM)")

llm_data = load_jsonl(LLM_JSONL)
human_data = load_jsonl(HUMAN_JSONL)

pending_ids = [rid for rid in llm_data if rid not in human_data]
# st.progress(len(human_data) / max(len(llm_data), 1))
# st.caption(f"Đã gán: {len(human_data)} / {len(llm_data)} mẫu")



# if not pending_ids:
#     st.success("Đã hoàn thành gán nhãn toàn bộ tập đối chứng!")
#     st.stop()
TARGET_SAMPLES = 500

st.progress(min(len(human_data) / TARGET_SAMPLES, 1.0))
st.caption(f"Đã gán: {len(human_data)} / {TARGET_SAMPLES} mẫu đối chứng")

if len(human_data) >= TARGET_SAMPLES or not pending_ids:
    st.success(f"Đã hoàn thành {len(human_data)} mẫu đối chứng!")
    st.stop()

if "current_id" not in st.session_state or st.session_state.current_id not in pending_ids:
    st.session_state.current_id = random.choice(pending_ids)

rid = st.session_state.current_id
item = llm_data[rid]

st.markdown(f"**ID:** `{rid}`")
st.info(item["text"])

col1, col2, col3 = st.columns(3)
for col, (lbl_id, lbl_name) in zip((col1, col2, col3), LABELS.items()):
    if col.button(f"{lbl_id}: {lbl_name.upper()}", use_container_width=True):
        append_jsonl(HUMAN_JSONL, {"id": rid, "text": item["text"], "human_label": lbl_id})
        del st.session_state.current_id
        st.rerun()