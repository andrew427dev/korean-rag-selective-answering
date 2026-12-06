#!/usr/bin/env python3
"""Check frozen public tables offline, using only the Python standard library."""
import argparse
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from rag_thesis.published_results import verify
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence',type=Path,default=ROOT/'evidence/final-submission')
    args=parser.parse_args()
    print(json.dumps(verify(args.evidence),ensure_ascii=False,indent=2))
