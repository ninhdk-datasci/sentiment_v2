#!/usr/bin/env python
"""Điểm vào của chương trình. Xem `python train.py --help` để biết cách dùng."""
from sentiment_analytics.config import parse_args
from sentiment_analytics.pipeline import run
 
if __name__ == "__main__":
    run(parse_args())
