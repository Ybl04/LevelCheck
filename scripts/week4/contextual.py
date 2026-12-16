"""Encode an evidence-centred passage per posting with frozen BERT-family MiniLM."""
import argparse
import json
import re
from collections import OrderedDict
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer

YEAR = re.compile(r"(?<!\d)(\d{1,2})\s*\+?\s*(?:-|to)?\s*(\d{1,2})?\s*\+?\s*(?:years?|yrs?)\b",re.I)
CUE = re.compile(r"\b(?:qualifications?|requirements?|bachelor'?s?|master's|doctoral|direct reports?|ownership|leadership)\b",re.I)
def locate(s):
    low=s.lower()
    found=[(int(m[1]),m.start(),m.end()) for m in YEAR.finditer(low) if int(m[1])<=20 and "experience" in low[max(0,m.start()-80):m.end()+80]]
    if found:
        _,a,b=max(found,key=lambda x:x[0])
        return a,b,"years"
    hit=CUE.search(s)
    return (hit.start(),hit.end(),"cue") if hit else (0,0,"head")

def main(week,out,checkpoint):
    torch.set_num_threads(3)
    tok=AutoTokenizer.from_pretrained(checkpoint,local_files_only=True)
    model=AutoModel.from_pretrained(checkpoint,local_files_only=True).eval()
    args = dict(add_special_tokens=False,verbose=False)
    data=pd.read_csv(week/"corpus_processed.csv.gz",usecols=["job_id","text_clean"])
    docs=[]
    records=[]
    for s in data.text_clean:
        a,b,kind=locate(s)
        # Use token-budgeted left and right contexts. The anchor begins inside the window.
        left=tok.encode(s[max(0,a-320):a],**args)[-14:]
        right=tok.encode(s[a:a+650],**args)[:46-len(left)]
        tokens=tuple([tok.cls_token_id]+left+right+[tok.sep_token_id])
        docs.append(tokens)
        records.append((kind,a,b))
    unique=list(OrderedDict.fromkeys(docs))
    lookup={k:i for i,k in enumerate(unique)}
    vecs=np.empty((len(unique),model.config.hidden_size),dtype=np.float32)
    # Stable length sorting reduces padding. Masked mean and L2 normalization match the checkpoint.
    ordered=sorted(range(len(unique)),key=lambda i:len(unique[i]))
    with torch.inference_mode():
        for start in range(0,len(ordered),48):
            rows=ordered[start:start+48]
            batch=tok.pad([{"input_ids":list(unique[i])} for i in rows],return_tensors="pt",padding=True)
            hidden=model(**batch).last_hidden_state
            mask=batch["attention_mask"].unsqueeze(-1)
            pooled=(hidden*mask).sum(1)/mask.sum(1)
            vecs[rows]=torch.nn.functional.normalize(pooled,dim=1).numpy()
            if start%4800==0:
                print("Encoded",start,"of",len(ordered),"distinct passages",flush=True)
    result=vecs[[lookup[k] for k in docs]]
    assert np.isfinite(result).all() and np.allclose(np.linalg.norm(result,axis=1),1,atol=.0001)
    manifest=pd.read_csv(out/"split_manifest.csv")
    assert np.array_equal(manifest.job_id,data.job_id)
    evidence=pd.DataFrame(records,columns=["anchor_kind","start_clean","end_clean"])
    evidence.insert(0,"job_id",data.job_id)
    evidence.to_csv(out/"context_offsets.csv",index=False)
    for part,group in manifest.groupby("split",sort=False):
        np.save(out/(part+"_minilm.npy"),result[group.index])
    (out/"context_stats.json").write_text(json.dumps(dict(checkpoint=checkpoint.name,model_type=model.config.model_type,
        width=model.config.hidden_size,wordpiece_vocab=len(tok),distinct_windows=len(unique),anchors=evidence.anchor_kind.value_counts().to_dict(),
        train_anchors=evidence.loc[manifest.split=="train","anchor_kind"].value_counts().to_dict(),budget=48),indent=2))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for name in ["week3","out","checkpoint"]:
        p.add_argument(name,type=Path)
    a=p.parse_args()
    main(a.week3,a.out,a.checkpoint)
