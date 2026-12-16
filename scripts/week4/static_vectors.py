"""Train CBOW on train lemmas and align two 50-dimensional static representations."""
import argparse
import gzip
import json
from pathlib import Path
import numpy as np
import pandas as pd
from gensim.models import Word2Vec

class Sentences:
    def __init__(self,texts):
        self.texts=texts
    def __iter__(self):
        for text in self.texts:
            yield text.split()

def main(week,out,glove):
    data=pd.read_csv(week/"corpus_processed.csv.gz",usecols=["job_id","text_lemma"],keep_default_na=False)
    m=pd.read_csv(out/"split_manifest.csv")
    assert np.array_equal(data.job_id,m.job_id)
    sentences=Sentences(data.loc[m.split=="train","text_lemma"])
    model=Word2Vec(sentences=sentences,vector_size=50,window=5,min_count=5,workers=1,sg=0,negative=5,
                   epochs=5,seed=42,sorted_vocab=1)
    words=model.wv.index_to_key
    vocab=model.wv.key_to_index
    vecs=np.array(model.wv.vectors)
    # Share the train-derived token inventory to isolate the effect of the embeddings.
    external=np.zeros_like(vecs)
    known=np.zeros(len(vocab),dtype=bool)
    with gzip.open(glove,"rt",encoding="utf-8") as f:
        declared,dim=map(int,next(f).split())
        assert dim==50
        for line in f:
            token,vals=line.rstrip().split(" ",1)
            j=vocab.get(token)
            if j is not None:
                external[j]=np.fromstring(vals,sep=" ",dtype=np.float32)
                known[j]=True
    (out/"static_vocab.json").write_text(json.dumps(words),encoding="utf-8")
    np.savez_compressed(out/"static_word_vectors.npz",word2vec=vecs,glove=external,glove_known=known)
    stats=dict(vocabulary=len(vocab),external_vocab=declared,glove_intersection=int(known.sum()),splits={})
    for part,frame in m.groupby("split",sort=False):
        vectors=np.zeros((2,len(frame),50),dtype=np.float32)
        total=seen=w2g=0
        for row,t in enumerate(data.loc[frame.index,"text_lemma"]):
            tokens=t.split()
            idx=np.array([vocab[token] for token in tokens if token in vocab],dtype=int)
            hit=idx[known[idx]]
            total+=len(tokens)
            seen+=len(idx)
            w2g+=len(hit)
            if len(idx):
                vectors[0,row]=vecs[idx].mean(axis=0)
            if len(hit):
                vectors[1,row]=external[hit].mean(axis=0)
        for k,name in enumerate(["word2vec","glove"]):
            np.save(out/(part+"_"+name+".npy"),vectors[k])
        stats["splits"][part]=dict(tokens=total,word2vec_hits=seen,glove_hits=w2g,
                                     zeros=(~vectors.any(axis=2)).sum(axis=1).tolist())
    (out/"static_stats.json").write_text(json.dumps(stats,indent=2))
    print(stats)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for arg in ["week3","out","glove"]:
        p.add_argument(arg,type=Path)
    a=p.parse_args()
    main(a.week3,a.out,a.glove)
