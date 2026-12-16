"""Plot training-only projections of two document representations."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import normalize

def main(out):
    m=pd.read_csv(out/"split_manifest.csv").query("split == 'train'")
    subset=pd.concat([g.sample(200,random_state=42) for _,g in m.groupby("label")]).sample(frac=1,random_state=42)
    palette=["#126A75","#C77D24","#5269AB","#923D72"]
    names=["Entry","Associate","Mid-Senior","Director+"]
    fig,axes=plt.subplots(1,2,figsize=(8.3,3.45))
    variance={}
    for ax,(key,title) in zip(axes,[("word2vec","Word2Vec document mean"),("minilm","MiniLM evidence passage")]):
        x=normalize(np.load(out/("train_"+key+".npy"),mmap_mode="r")[subset.split_row])
        p=PCA(2,svd_solver="full").fit(x)
        z=p.transform(x)
        variance[key]=p.explained_variance_ratio_.tolist()
        for k,name in enumerate(names):
            take=subset.label.to_numpy()==k
            ax.scatter(z[take,0],z[take,1],s=10,alpha=.44,color=palette[k],linewidth=0,label=name)
        ax.set_title(title,fontsize=11,loc="left",weight="bold")
        ax.set_xlabel(f"PC1 ({100*variance[key][0]:.1f}% of variance)",fontsize=9)
        ax.set_ylabel(f"PC2 ({100*variance[key][1]:.1f}%)",fontsize=9)
        ax.spines[["right","top"]].set_visible(False)
        ax.tick_params(labelsize=8)
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="lower center",ncol=4,frameon=False,fontsize=9)
    fig.tight_layout(rect=(0,.10,1,1))
    fig.savefig(out/"representation_map.png",dpi=190,bbox_inches="tight")
    plt.close(fig)
    (out/"geometry_stats.json").write_text(json.dumps(variance,indent=2))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    main(p.parse_args().out)
