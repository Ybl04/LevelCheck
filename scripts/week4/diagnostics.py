"""Validation-only linear probes, group bootstrap and nearest-training-document audit."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.svm import LinearSVC
from sklearn.preprocessing import normalize,StandardScaler
from sklearn.metrics import f1_score,cohen_kappa_score,recall_score

METHODS=["bow","tfidf","word2vec","glove","minilm","evidence","tfidf_evidence"]
def load(out,part,name):
    if name in ["tfidf","bow"]:
        return sparse.load_npz(out/(part+"_"+name+".npz")).astype(np.float32)
    return np.load(out/(part+"_"+name+".npy"))

def main(week,out,methods):
    m=pd.read_csv(out/"split_manifest.csv")
    train=m[m.split=="train"].reset_index(drop=True)
    val=m[m.split=="validation"].reset_index(drop=True)
    result_file=out/"diagnostics.json"
    result=json.loads(result_file.read_text()) if result_file.exists() else {}
    for method in methods:
        print("Validation probe",method,flush=True)
        if method in ["evidence","tfidf_evidence"]:
            a,b=load(out,"train","evidence"),load(out,"validation","evidence")
            scale=StandardScaler().fit(a)
            a,b=normalize(scale.transform(a)),normalize(scale.transform(b))
            if method=="tfidf_evidence":
                a=sparse.hstack([load(out,"train","tfidf"),a],format="csr")/np.sqrt(2)
                b=sparse.hstack([load(out,"validation","tfidf"),b],format="csr")/np.sqrt(2)
        else:
            a,b=load(out,"train",method),load(out,"validation",method)
            if method not in ["tfidf","minilm"]:
                a,b=normalize(a),normalize(b)
        model=LinearSVC(C=1,class_weight="balanced",dual=True,random_state=42,max_iter=3000)
        model.fit(a,train.label)
        pred=model.predict(b)
        result[method]=dict(macro_f1=f1_score(val.label,pred,average="macro"),qwk=cohen_kappa_score(val.label,pred,weights="quadratic"),
            recall=recall_score(val.label,pred,average=None).tolist(),iterations=int(model.n_iter_))
        path=out/"validation_predictions.csv"
        preds=pd.read_csv(path) if path.exists() else val[["job_id","group_id","label"]].copy()
        assert np.array_equal(preds.job_id,val.job_id)
        preds[method]=pred
        preds.to_csv(path,index=False)
        if method=="tfidf":
            # Balanced validation sample checks retrieval geometry without using test labels.
            sample=pd.concat([g.sample(n=32,random_state=42) for _,g in val.groupby("label")])
            nearest=[]
            for ids in np.array_split(sample.index.to_numpy(),16):
                sim=(b[ids]@a.T).toarray()
                best=sim.argmax(axis=1)
                nearest.extend(zip(ids,best,sim[np.arange(len(ids)),best].tolist()))
            raw=pd.read_csv(week/"corpus_processed.csv.gz",usecols=["job_id","text_lemma"]).set_index("job_id")
            def grams(id_):
                w=raw.at[id_,"text_lemma"].split()
                return set(zip(w,w[1:],w[2:],w[3:],w[4:]))
            rows=[]
            for v,t,cos in nearest:
                vi,ti=int(val.job_id[v]),int(train.job_id[t])
                u,w=grams(vi),grams(ti)
                rows.append([vi,ti,cos,len(u&w)/max(1,len(u|w))])
            audit=pd.DataFrame(rows,columns=["val_job_id","nearest_train_job_id","cosine","jaccard_5gram"])
            audit.to_csv(out/"validation_neighbors.csv",index=False)
            result["neighbors"]=dict(n=len(audit),median=audit.cosine.median(),max=audit.cosine.max(),
                above90=int((audit.cosine>=.90).sum()),above82j=int((audit.jaccard_5gram>=.82).sum()))
        result_file.write_text(json.dumps(result,indent=2))
        del a,b,model
    if set(METHODS)<=set(result):
        # Paired interval for the hybrid gain, resampling entire validation groups.
        preds=pd.read_csv(out/"validation_predictions.csv")
        g,idx=np.unique(preds.group_id,return_inverse=True)
        blocks=np.zeros((2,len(g),4,4),dtype=int)
        for k,method in enumerate(["tfidf","tfidf_evidence"]):
            np.add.at(blocks[k],(idx,preds.label.to_numpy(),preds[method].to_numpy()),1)
        rng=np.random.default_rng(42)
        delta=[]
        for _ in range(1000):
            confusion=blocks[:,rng.integers(len(g),size=len(g))].sum(axis=1)
            scores=(2*np.diagonal(confusion,axis1=1,axis2=2)/(confusion.sum(1)+confusion.sum(2))).mean(1)
            delta.append(scores[1]-scores[0])
        result["paired_hybrid_minus_tfidf"]=np.quantile(delta,[.025,.975]).tolist()
        result_file.write_text(json.dumps(result,indent=2))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("week3",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("methods",nargs="*",default=METHODS)
    a=p.parse_args()
    main(a.week3,a.out,a.methods)
