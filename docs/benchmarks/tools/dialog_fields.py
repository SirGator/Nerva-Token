"""Separate exact answers, JSON structure and per-field correctness in practice runs."""
from collections import Counter
import json
from pathlib import Path
import gzip
import argparse


def fields(rows,split):
    counts=Counter()
    for r in rows:
        if r["split"]!=split or r["group"]!="json":
            continue
        counts["cases"]+=1
        if r["stop"]!="stop":
            continue
        def unique(keys):
            if len(keys)!=len(dict(keys)):
                raise ValueError("duplicate key")
            return dict(keys)
        try:
            candidate=json.loads(r["text"],object_pairs_hook=unique)
        except (ValueError,RecursionError):
            continue
        counts["parsed"]+=1
        answer=json.loads(r["target"])
        if type(candidate) is not type(answer):
            continue
        if isinstance(answer,dict):
            if candidate.keys()!=answer.keys():
                continue
            received=[candidate[k] for k in answer]
            target=list(answer.values())
        elif isinstance(answer,list) and len(candidate)==len(answer):
            received,target=candidate,answer
        else:
            continue
        if list(map(type,received))!=list(map(type,target)):
            continue
        counts["schema"]+=1
        counts["text"]+=received[0]==target[0]
        counts["number"]+=received[1]==target[1]
        counts["both"]+=received==target
    return dict(counts)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive",type=Path)
    for result in json.loads(gzip.decompress(cli.parse_args().archive.read_bytes()))["results"]:
        print(*result["metadata"]["settings"])
        for split in ("train","pair","language"):
            print(split,fields(result["answers"],split))
