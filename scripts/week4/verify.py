"""Verify artifact shapes, split boundaries and selected reconstructions from source text."""
import argparse
import gzip
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import normalize

def main(week,out):
    m=pd.read_csv(out/"split_manifest.csv")
    d=pd.read_csv(week/"corpus_processed.csv.gz",usecols=["job_id","text_lemma","years","text_clean"],keep_default_na=False)
    assert m.job_id.is_unique and np.array_equal(m.job_id,d.job_id)
    assert (m.groupby("group_id").split.nunique()==1).all()
    dev=set(pd.read_csv(week/"dev_sample_ids.csv").job_id)
    assert len(dev)==6000 and dev==set(m.loc[m.week3_dev,"job_id"]) and dev<=set(m.loc[m.split=="train","job_id"])
    vocab=json.loads((out/"lexical_vocab.json").read_text())
    weights=np.load(out/"lexical_weights.npz")
    idf=weights["idf"]
    cv=CountVectorizer(vocabulary={w:i for i,w in enumerate(vocab)},token_pattern=r"\S+",ngram_range=(1,2),lowercase=False)
    words=json.loads((out/"static_vocab.json").read_text())
    ix={w:i for i,w in enumerate(words)}
    tab=np.load(out/"static_word_vectors.npz")
    w2v,glove,known=tab["word2vec"],tab["glove"],tab["glove_known"]
    features=json.loads((out/"evidence_features.json").read_text())
    anchors=pd.read_csv(out/"context_offsets.csv")
    assert np.array_equal(anchors.job_id,m.job_id)
    checked_rows=0
    with gzip.open(out/"evidence_spans.jsonl.gz","rt") as f:
        for i,line in enumerate(f):
            jid,spans=json.loads(line)
            assert jid==d.job_id.iat[i]
            assert all(0<=start<end<=len(d.text_clean.iat[i]) for _,start,end,_ in spans)
            checked_rows+=1
    assert checked_rows==len(m)
    for part,frame in m.groupby("split",sort=False):
        n=len(frame)
        assert np.array_equal(frame.split_row,np.arange(n))
        assert np.array_equal(np.load(out/(part+"_labels.npy")),frame.label)
        counts=sparse.load_npz(out/(part+"_bow.npz"))
        tf=sparse.load_npz(out/(part+"_tfidf.npz"))
        assert counts.shape==tf.shape==(n,len(vocab)) and (counts.data>0).all()
        assert np.all(np.isfinite(tf.data)) and np.allclose(tf.multiply(tf).sum(1),1,atol=1e-5)
        if part=="train":
            assert np.array_equal(counts.getnnz(axis=0),weights["train_df"])
        sample=np.random.default_rng(42).choice(n,32,replace=False)
        rows=d.iloc[frame.index[sample]]
        rec=cv.transform(rows.text_lemma)
        assert (rec!=counts[sample]).nnz==0
        rec=rec.astype(np.float32)
        rec.data=(1+np.log(rec.data))*idf[rec.indices]
        gap=(normalize(rec)-tf[sample]).data
        assert not len(gap) or np.max(np.abs(gap))<1e-5
        for name,width in [("word2vec",50),("glove",50),("minilm",384),("evidence",len(features))]:
            x=np.load(out/(part+"_"+name+".npy"),mmap_mode="r")
            assert x.shape==(n,width) and x.dtype==np.float32 and np.isfinite(x).all()
            if name=="minilm":
                assert np.allclose(np.linalg.norm(x,axis=1),1,atol=1e-4)
            elif name=="evidence":
                assert np.array_equal(x[:,1],(d.iloc[frame.index].years!="").astype(float))
            else:
                v=w2v if name=="word2vec" else glove
                for j,txt in zip(sample,rows.text_lemma):
                    idx=np.array([ix[w] for w in txt.split() if w in ix],dtype=int)
                    if name=="glove":
                        idx=idx[known[idx]]
                    assert np.allclose(x[j],v[idx].mean(0) if len(idx) else 0,atol=1e-6)
    print("Verified six matrices per split, labels and row identities, all evidence offsets, train frequencies and 96 source-text reconstructions.")
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("week3",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    main(a.week3,a.out)
