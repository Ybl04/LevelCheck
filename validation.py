"""Validate dataset statistics and feature outputs."""
"""Check fresh calculations against the compact submitted baseline."""
import gzip
import hashlib
import json
def text_hash(path):
    return hashlib.sha256(path.read_text(encoding="utf-8").encode()).hexdigest()
def content_hash(path):
    h=hashlib.sha256()
    with (gzip.open(path,"rb") if path.suffix==".gz" else path.open("rb")) as stream:
        for chunk in iter(lambda:stream.read(2**20),b""):
            h.update(chunk)
    return h.hexdigest()
def values(actual,expected,path):
    if isinstance(expected,dict):
        assert set(actual)==set(expected),path
        for key in expected:
            values(actual[key],expected[key],path+"/"+key)
    elif isinstance(expected,list):
        assert len(actual)==len(expected),path
        for i,(a,b) in enumerate(zip(actual,expected)):
            values(a,b,path+"/"+str(i))
    elif isinstance(expected,float):
        assert abs(actual-expected)<=1e-6,(path,actual,expected)
    else:
        assert actual==expected,(path,actual,expected)
def compare(baseline,folder,week):
    checked=[]
    for name,expected in baseline[f"week{week}"].items():
        actual=folder/name
        if week in [2,3]:
            assert actual.read_text(encoding="utf-8").split()==expected.split(),name
        elif "sha256" in expected:
            assert text_hash(actual)==expected["sha256"],name
        else:
            values(json.loads(actual.read_text()),expected["values"],name)
        checked.append(name)
    if week==3:
        for name,expected in baseline["week3_content"].items():
            assert content_hash(folder/name)==expected,name
            checked.append(name)
    (folder/"verification.json").write_text(json.dumps(dict(week=week,status="passed",checked=checked),indent=2))
    print(f"Week {week}: {len(checked)} comparisons passed.",flush=True)
