"""Measure head truncation with the actual WordPiece tokenizer on training postings."""
import argparse
import json
from pathlib import Path
import pandas as pd
from transformers import AutoTokenizer
from contextual import locate

def main(week,out,checkpoint):
    data=pd.read_csv(week/"corpus_processed.csv.gz",usecols=["job_id","text_clean"])
    m=pd.read_csv(out/"split_manifest.csv")
    data=data.merge(m[["job_id","split","label"]],on="job_id",validate="one_to_one")
    sample=data[data.split=="train"].sample(2000,random_state=42)
    tok=AutoTokenizer.from_pretrained(checkpoint,local_files_only=True)
    enc=tok(sample.text_clean.tolist(),add_special_tokens=False,return_offsets_mapping=True,truncation=False,verbose=False)
    found=0
    head={k:0 for k in [46,254,510]}
    for s,offsets in zip(sample.text_clean,enc["offset_mapping"]):
        a,b,kind=locate(s)
        if kind!="years":
            continue
        found+=1
        for lim in head:
            head[lim]+=int(b<=offsets[min(lim,len(offsets))-1][1])
    (out/"window_audit.json").write_text(json.dumps(dict(sample=len(sample),years=found,head_kept=head),indent=2))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for name in ["week3","out","checkpoint"]:
        p.add_argument(name,type=Path)
    a=p.parse_args()
    main(a.week3,a.out,a.checkpoint)
