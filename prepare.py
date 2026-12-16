
"""Prepare the checksum-verified dataset and pretrained inputs."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import urllib.request
from zipfile import ZipFile
ROOT=Path(__file__).resolve().parent
BASELINE=json.loads((ROOT/"reference/baseline.json").read_text(encoding="utf-8"))
def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda:stream.read(2**20),b""):
            h.update(chunk)
    return h.hexdigest()
def download(url,target,expected):
    target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists() and sha(target)==expected:
        return
    temporary=target.with_suffix(target.suffix+".partial")
    try:
        urllib.request.urlretrieve(url,temporary)
        if sha(temporary)!=expected:
            raise ValueError(f"Checksum differs for {target}")
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw",type=Path,help="Original postings.csv")
    p.add_argument("--download-raw",action="store_true")
    p.add_argument("--external",action="store_true")
    p.add_argument("--data",type=Path,default=ROOT/"local/data")
    a=p.parse_args()
    data=a.data.resolve()
    target=data/"raw/postings.csv"
    target.parent.mkdir(parents=True,exist_ok=True)
    expected=BASELINE["inputs"]["data/raw/postings.csv"]
    if a.raw:
        if sha(a.raw)!=expected:
            raise ValueError("The input CSV differs from the submitted dataset.")
        if a.raw.resolve()!=target:
            shutil.copy2(a.raw,target)
    if a.download_raw and not target.exists():
        archive=data/"raw/kaggle.zip"
        temporary=target.with_suffix(".partial")
        try:
            urllib.request.urlretrieve("https://www.kaggle.com/api/v1/datasets/download/arshkon/linkedin-job-postings",archive)
            with ZipFile(archive) as z:
                names=[n for n in z.namelist() if Path(n).name=="postings.csv"]
                if len(names)!=1:
                    raise ValueError("Expected one postings.csv in the archive.")
                with z.open(names[0]) as source,temporary.open("wb") as destination:
                    shutil.copyfileobj(source,destination)
            if sha(temporary)!=expected:
                raise ValueError("The downloaded dataset differs from the report input.")
            temporary.replace(target)
        finally:
            archive.unlink(missing_ok=True)
            temporary.unlink(missing_ok=True)
    if target.exists() and sha(target)!=expected:
        raise ValueError("Raw input checksum differs from the report dataset.")
    if a.external:
        download("https://github.com/piskvorky/gensim-data/releases/download/glove-wiki-gigaword-50/glove-wiki-gigaword-50.gz",
                 data/"external/glove-wiki-gigaword-50.gz",BASELINE["inputs"]["data/external/glove-wiki-gigaword-50.gz"])
        revision=BASELINE["provenance"]["minilm_revision"]
        for name,digest in BASELINE["minilm"].items():
            download(f"https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/{revision}/{name}",
                     data/"external/minilm"/revision/name,digest)
    print("Input preparation completed.")
if __name__=="__main__":
    main()
