"""Generate numeric features and readable offsets in the Week 3 cleaned text."""
import argparse
import gzip
import json
import re
from pathlib import Path
import numpy as np
import pandas as pd

YEAR=re.compile(r"(?<!\d)(\d{1,2})\s*\+?\s*(?:-|to)?\s*(\d{1,2})?\s*\+?\s*(?:years?|yrs?)\b",re.I)
DEGREES=[r"\b(?:high school|ged)\b",r"\bassociate(?:'s|s)?\s+degree\b",
         r"\b(?:bachelor(?:'s|s)?|bsc)\b|\bb\.(?:s|sc)\.(?!\w)",
         r"\b(?:masters|msc|mba)\b|\bmaster(?:'s|\s+(?:degree|of))\b|\bm\.(?:s|sc)\.(?!\w)",
         r"\b(?:ph\.?d\.?|doctorate|doctoral)\b"]
CUES=[("lead",r"\b(?:lead|leads|leading|led)\b"),("manage",r"\bmanag\w*"),
      ("mentor",r"\b(?:mentor\w*|coach\w*)\b"),("own",r"\bown(?:s|ed|ership)?\b"),
      ("strategy",r"\bstrateg\w*"),("stakeholders",r"\bstakeholders?\b"),
      ("direct_reports",r"\bdirect reports?\b"),("cross_functional",r"\bcross[- ]functional\b"),
      ("budget",r"\bbudgets?\b"),("roadmap",r"\broadmaps?\b")]
DEG=re.compile("|".join(f"(?P<d{i}>{v})" for i,v in enumerate(DEGREES,1)),re.I)
LEAD=re.compile("|".join(f"(?P<{name}>{v})" for name,v in CUES),re.I)
SOFT=re.compile(r"\b(?:preferred|preferably|desirable|ideally|a plus)\b",re.I)
HARD=re.compile(r"\b(?:must|required|minimum|at least|mandatory)\b",re.I)
FEATURES=["max_years_lower_bound","years_observed","hard_cue_near_years","soft_cue_near_years"]+[
    "mentions_"+k for k in ["high_school","associate_degree","bachelor","master","doctorate"]]+["count_"+name for name,_ in CUES]

def main(week,out):
    data=pd.read_csv(week/"corpus_processed.csv.gz",usecols=["job_id","years","text_clean"])
    manifest=pd.read_csv(out/"split_manifest.csv")
    assert np.array_equal(data.job_id,manifest.job_id)
    x=np.zeros((len(data),len(FEATURES)),dtype=np.float32)
    examples=[]
    with gzip.open(out/"evidence_spans.jsonl.gz","wt",encoding="utf-8") as f:
        for i,row in enumerate(data.itertuples(index=False)):
            text=row.text_clean
            low=text.lower()
            spans=[]
            best=None
            for m in YEAR.finditer(low):
                a,b=m.span()
                value=int(m[1])
                if value>20 or "experience" not in low[max(0,a-80):b+80]:
                    continue
                spans.append(["years",a,b,value])
                if best is None or value>best[2]:
                    best=(a,b,value)
            if best is not None:
                a,b,value=best
                context=low[max(0,a-60):b+60]
                x[i,:4]=[value,1,bool(HARD.search(context)),bool(SOFT.search(context))]
                if manifest.split[i]=="train" and manifest.label[i]==0 and value==5 and x[i,3] and len(examples)<15:
                    examples.append([int(row.job_id),text[max(0,a-45):b+60]])
            assert (pd.isna(row.years) and best is None) or (best is not None and best[2]==row.years)
            for m in DEG.finditer(text):
                k=int(m.lastgroup[1:])
                x[i,3+k]=1
                spans.append(["degree",m.start(),m.end(),k])
            for m in LEAD.finditer(text):
                k=FEATURES.index("count_"+m.lastgroup)
                x[i,k]+=1
                spans.append([m.lastgroup,m.start(),m.end(),1])
            f.write(json.dumps([int(row.job_id),spans],separators=(",",":"))+"\n")
    for part,group in manifest.groupby("split",sort=False):
        np.save(out/(part+"_evidence.npy"),x[group.index])
    (out/"evidence_features.json").write_text(json.dumps(FEATURES,indent=2))
    train=x[manifest.split=="train"]
    stats=dict(training_n=len(train),counts=np.count_nonzero(train,axis=0).tolist(),examples=examples)
    (out/"evidence_stats.json").write_text(json.dumps(stats,indent=2))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("week3",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    main(a.week3,a.out)
