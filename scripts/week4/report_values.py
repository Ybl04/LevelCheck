"""Small, source-linked checks used by the narrative tables and worked example."""
from pathlib import Path
import argparse,json,hashlib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.preprocessing import normalize

def main(week,out):
    m=pd.read_csv(out/"split_manifest.csv")
    d=pd.read_csv(week/"corpus_processed.csv.gz",usecols=["job_id","text_lemma","text_clean","level4"],keep_default_na=False)
    assert np.array_equal(m.job_id,d.job_id)
    keys=d.text_lemma.map(lambda s:hashlib.sha256(s.encode()).digest())
    mixed=d.groupby(keys).level4.nunique()
    mixed_rows=keys.isin(mixed[mixed>1].index)
    stats=dict(mixed_groups=int((mixed>1).sum()),mixed_rows=int(mixed_rows.sum()),mixed_by_split=m[mixed_rows].split.value_counts().to_dict())
    sample=pd.concat([g.sample(3000,random_state=42) for _,g in d.groupby("level4")])
    stats["ngram_eda_splits"]=m[m.job_id.isin(sample.job_id)].split.value_counts().to_dict()
    vocab=json.loads((out/"static_vocab.json").read_text())
    static=np.load(out/"static_word_vectors.npz")
    stats["neighbors"]={}
    for method in ["word2vec","glove"]:
        arr=normalize(static[method])
        query=vocab.index("mentor")
        dist=arr@arr[query]
        dist[query]=-2
        top=np.argsort(-dist)[:4]
        stats["neighbors"][method]=[[vocab[t],round(float(dist[t]),3)] for t in top]
    vocab=json.loads((out/"lexical_vocab.json").read_text())
    index={v:i for i,v in enumerate(vocab)}
    counts=sparse.load_npz(out/"train_bow.npz")
    tfidf=sparse.load_npz(out/"train_tfidf.npz")
    e=np.load(out/"train_evidence.npy")
    f=json.loads((out/"evidence_features.json").read_text())
    stats["examples"]=[]
    for job in [3884832576,3884440240]:
        row=m.loc[m.job_id==job].iloc[0]
        assert row.split=="train"
        pos=int(row.split_row)
        stats["examples"].append(dict(job=job,label=row.level4,features={k:float(e[pos,f.index(k)]) for k in f[:9]},
            terms={w:[int(counts[pos,index[w]]),round(float(tfidf[pos,index[w]]),5)] for w in ["5","+","5 +","experience","prefer"]}))
    (out/"report_values.json").write_text(json.dumps(stats,indent=2))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("week3",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    main(a.week3,a.out)
