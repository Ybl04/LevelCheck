"""Build deterministic group-disjoint partitions from the two prior project folders."""
import argparse
import hashlib
import json
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
import numpy as np
import pandas as pd
from numba import njit

ORDER = ["Entry", "Associate", "Mid-Senior", "Director+"]
PARTS = ["train", "validation", "test"]

@njit
def fingerprint(ids):
    # A mixed rolling 5-token hash, then one-permutation minimum in each of 64 bins.
    hashes = np.empty(max(1, len(ids)-4), dtype=np.uint64)
    for i in range(len(hashes)):
        h = np.uint64(14695981039346656037)
        for j in range(i, min(i+5, len(ids))):
            h = (h ^ np.uint64(ids[j])) * np.uint64(1099511628211)
        h = (h ^ (h >> np.uint64(30))) * np.uint64(0xbf58476d1ce4e5b9)
        h = (h ^ (h >> np.uint64(27))) * np.uint64(0x94d049bb133111eb)
        hashes[i] = h ^ (h >> np.uint64(31))
    return hashes

def main(week, out):
    out.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(week/"corpus_processed.csv.gz", usecols=["job_id","level4","text_lemma"], keep_default_na=False)
    meta = pd.read_csv(week/"postings.csv", usecols=["job_id","company_id","company_name"])
    data = data.merge(meta, on="job_id", how="left", validate="one_to_one", indicator=True)
    assert data._merge.eq("both").all() and data.job_id.is_unique
    dev = pd.read_csv(week/"dev_sample_ids.csv").job_id
    assert dev.is_unique and dev.isin(data.job_id).all()
    ids = data.job_id.to_numpy()
    y = pd.Categorical(data.level4, categories=ORDER, ordered=True).codes
    n = len(data)
    parents = list(range(n))
    def root(i):
        while i != parents[i]:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i
    def union(i,j):
        i,j = root(i),root(j)
        if i != j:
            parents[max(i,j)] = min(i,j)
    names = data.company_name.fillna("").str.lower().str.split().str.join(" ")
    companies, seen_names, same = {}, {}, {}
    for i, (cid,name,txt) in enumerate(zip(data.company_id,names,data.text_lemma)):
        if pd.notna(cid):
            union(i, companies.setdefault(int(cid),i))
        if name:
            union(i, seen_names.setdefault(name,i))
        # Equal post-cleaning token sequences stay together, including anonymous postings.
        union(i,same.setdefault(hashlib.sha256(txt.encode()).digest(),i))
    print("Employer and exact text groups",len({root(i) for i in range(n)}),flush=True)
    text = data.text_lemma.tolist()
    words = {}
    def shingles(i):
        a = np.fromiter((words.setdefault(t,len(words)+1) for t in text[i].split()), dtype=np.uint64)
        return fingerprint(a)
    @lru_cache(maxsize=256)
    def shingle_set(i):
        return set(shingles(i).tolist())
    mask = np.uint64(63)
    empty = np.iinfo(np.uint64).max
    bands = [defaultdict(list) for _ in range(8)]
    candidates = verified = 0
    for i in range(n):
        h = shingles(i)
        sig = np.full(64,empty,dtype=np.uint64)
        np.minimum.at(sig, (h & mask).astype(np.int64), h)
        other = set()
        for k, index in enumerate(bands):
            row = sig[k*8:k*8+8]
            if np.all(row==empty):
                continue
            key = row.tobytes()
            bucket = index[key]
            other.update(bucket)
            bucket.append(i)
        for j in sorted(other):
            if root(i)==root(j):
                continue
            candidates += 1
            a,b = shingle_set(i),shingle_set(j)
            if len(a & b) >= .82 * len(a | b):
                union(i,j)
                verified += 1
    groups = np.array([ids[root(i)] for i in range(n)])
    frame = pd.DataFrame(dict(job_id=ids,level4=data.level4,label=y,group_id=groups,week3_dev=data.job_id.isin(dev)))
    counts = pd.crosstab(frame.group_id,frame.label).reindex(columns=range(4),fill_value=0)
    pinned = set(frame.loc[frame.week3_dev,"group_id"])
    group_idx = counts.index.to_numpy()
    mat = counts.to_numpy()
    fixed = np.isin(group_idx,list(pinned))
    targets = np.outer([.70,.15,.15],mat.sum(axis=0))
    assigned = np.zeros(len(mat),dtype=int)
    totals = np.zeros((3,4),dtype=int)
    totals[0] = mat[fixed].sum(axis=0)
    rng = np.random.default_rng(42)
    shuffled = rng.permutation(np.where(~fixed)[0])
    ordered = shuffled[np.argsort(-mat[shuffled].sum(axis=1),kind="stable")]
    for i in ordered:
        # Change in squared relative class-count error; groups may never be divided.
        delta = (((totals+mat[i]-targets)**2-(totals-targets)**2)/targets**2).sum(axis=1)
        split = int(delta.argmin())
        assigned[i] = split
        totals[split] += mat[i]
    frame["split"] = frame.group_id.map(dict(zip(group_idx,np.array(PARTS)[assigned])))
    frame["split_row"] = frame.groupby("split",sort=False).cumcount()
    assert frame.groupby("group_id").split.nunique().max()==1 and (frame.loc[frame.week3_dev,"split"]=="train").all()
    assert (totals>0).all() and set(y)==set(range(4))
    frame.to_csv(out/"split_manifest.csv", index=False)
    stats = dict(counts=totals.tolist(),groups=len(mat),largest=int(mat.sum(1).max()),pinned_groups=len(pinned),
                 pinned_rows=int(mat[fixed].sum()),candidate_checks=candidates,
                 joined_near=verified,missing_employer=int((names.eq("") & data.company_id.isna()).sum()),
                 group_counts=[int((assigned==k).sum()) for k in range(3)],exact_extra=n-len(same))
    (out/"split_stats.json").write_text(json.dumps(stats,indent=2))
    print(stats,flush=True)

if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("week3",type=Path)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    main(args.week3,args.out)
