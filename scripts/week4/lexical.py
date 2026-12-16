"""Fit sparse count and TF-IDF representations on the training partition."""
import argparse
import gc
import json
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer,TfidfTransformer

def main(week,out):
    data=pd.read_csv(week/"corpus_processed.csv.gz",usecols=["job_id","text_lemma"],keep_default_na=False)
    m=pd.read_csv(out/"split_manifest.csv")
    assert np.array_equal(data.job_id,m.job_id)
    df=Counter()
    for t in data.loc[m.split=="train","text_lemma"]:
        words=t.split()
        terms=set(words)
        terms.update(a+" "+b for a,b in zip(words,words[1:]))
        df.update(terms)
    stats={"df_sweep":{str(k):sum(v>=k for v in df.values()) for k in [1,2,5,10]},
           "n_train":int((m.split=="train").sum())}
    terms=sorted(term for term,f in df.items() if f>=5)
    term_df=np.array([df[t] for t in terms],dtype=np.int32)
    stats["unigrams"]=sum(" " not in term for term in terms)
    stats["bigrams"]=len(terms)-stats["unigrams"]
    stats["cue_df"]={t:df[t] for t in ["5","+","5 +","at least","no experience","year experience","direct report","own","or"]}
    del df
    gc.collect()
    vocab={w:i for i,w in enumerate(terms)}
    vectorizer=CountVectorizer(vocabulary=vocab,token_pattern=r"\S+",ngram_range=(1,2),lowercase=False,dtype=np.int32)
    (out/"lexical_vocab.json").write_text(json.dumps(terms),encoding="utf-8")
    idf=(1+np.log((1+stats["n_train"])/(1+term_df.astype(np.float64)))).astype(np.float32)
    np.savez_compressed(out/"lexical_weights.npz",train_df=term_df,idf=idf)
    weight=TfidfTransformer(norm="l2",sublinear_tf=True,smooth_idf=True)
    weight.idf_=idf
    stats["splits"]={}
    for part,frame in m.groupby("split",sort=False):
        texts=data.loc[frame.index,"text_lemma"]
        counts=vectorizer.transform(texts)
        weighted=weight.transform(counts.astype(np.float32))
        assert weighted.shape==counts.shape and counts.nnz==weighted.nnz
        sparse.save_npz(out/(part+"_bow.npz"),counts)
        sparse.save_npz(out/(part+"_tfidf.npz"),weighted)
        np.save(out/(part+"_labels.npy"),frame.label.to_numpy(np.int8))
        hit=total=0
        for t in texts:
            words=t.split()
            hit+=sum(w in vocab for w in words)
            total+=len(words)
        stats["splits"][part]=dict(shape=list(counts.shape),nnz=counts.nnz,empty=int((counts.getnnz(axis=1)==0).sum()),
            token_hits=hit,tokens=total,density=counts.nnz/(counts.shape[0]*counts.shape[1]))
        del counts,weighted
        gc.collect()
    (out/"lexical_stats.json").write_text(json.dumps(stats,indent=2))
    print(stats)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("week3",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    main(a.week3,a.out)
