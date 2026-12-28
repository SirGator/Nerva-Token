"""A four-corner decision in two reversed dictionaries. Both cues are required."""
from collections import Counter
import argparse
from itertools import product
from math import exp, isfinite
from pathlib import Path
from statistics import mean, median

from direct_local_distribution import nll
from direct_local_pairing import EXAMPLE, collect, read, winner
from direct_local_transfer import ARMS, SWAPS

ROOT = Path(__file__).resolve().parents[1] / "direct-local-switch"
TEST = range(15746, 15766)
PREFIX = (EXAMPLE,"--local-pairing","switch")
FACTOR = .09375


def verify(rows, seeds, arms, controls=True):
    data, config, cycles = {}, {}, {}
    for r in rows:
        a = r["arm"]
        s,d,i,m = (int(r[k]) for k in ("seed","shift","color","operation"))
        key = a,s,d,i,m
        assert key not in data and int(r["target"]) == i ^ (m-2) ^ d
        y = int(r["target"])
        choice, stop = int(r["choice"]), int(r["stop"])
        output = [tuple(map(float,r[k].split(","))) for k in ("logits","final")]
        assert all(len(vector)==5 and all(isfinite(x) for x in vector) for vector in output)
        x,z = output
        assert choice==winner(x) and 0<=stop<=5
        if choice==y:
            assert stop==winner(z)
        if choice==5:
            assert stop==5
        edges = e,b,le,lb = tuple(int(r[k]) for k in ("e","i","live_e","live_i"))
        assert 0<=le<=e and 0<=lb<=b and e+b<=80
        assert config.setdefault(key[:3],edges)==edges
        if a in SWAPS:
            ids = tuple(map(int,r["cycle"].split(",")))
            assert sorted(ids)==list(range(14,256,5)) and cycles.setdefault((a,s),ids)==ids
        else:
            assert not r["cycle"]
        correct = choice==y and stop==4
        gap = x[y]-x[1-y]
        prob = exp(-nll(x,y,FACTOR)-nll(z,4,FACTOR))
        data[key] = (correct, choice==y, gap, prob, choice)
    assert set(data)==set(product(arms,seeds,(0,1),(0,1),(2,3)))
    if controls:
        for s,d in product(seeds,(0,1)):
            assert len({cycles[a,s] for a in SWAPS})==4
            orig = e,b,le,lb = config["local",s,d]
            assert config["random",s,d][:2]==(e,b)
            assert config["block-e",s,d]==(e,b,0,lb)
            assert config["block-i",s,d]==(e,b,le,0)
            for a in ("no-write","zeroed",*SWAPS):
                assert config[a,s,d]==orig
    return data


def summarize(data, seeds, arm):
    groups, rows = {}, []
    for s,d in product(seeds,(0,1)):
        cases = [data[arm,s,d,i,m] for i,m in product((0,1),(2,3))]
        rows.extend(cases)
        gaps = [r[2] for r in cases]
        # The mean of the four signed gaps is the alternating component.
        groups[s,d] = all(r[0] for r in cases), mean(gaps), min(gaps), mean(r[3] for r in cases)
    graph = {s:mean(groups[s,d][3] for d in (0,1)) for s in seeds}
    full = sum(all(groups[s,d][0] for d in (0,1)) for s in seeds)
    ok, color, gaps, prob, choices = zip(*rows)
    squares, interaction, worst, _ = zip(*groups.values())
    assert all(lo<=mix+1e-10 for mix,lo in zip(interaction,worst))
    print(arm,full,sum(squares),sum(ok),sum(color),sum(x>0 for x in gaps),gaps.count(0),
          sum(x>0 for x in interaction),sum(x>0 for x in worst),round(mean(interaction),7),
          round(median(worst),7),round(mean(prob),7),dict(sorted(Counter(choices).items())))
    return full, graph


def report(data, seeds=TEST):
    print("arm graphs squares ends color binary ties positive-mixed positive-min mean-mixed median-min probability choices")
    scores = {a:summarize(data,seeds,a) for a in ARMS}
    success, p = scores["local"]
    print("quality",success>=16 and success>=scores["random"][0]+12)
    diff = [p[s]-mean(scores[a][1][s] for a in SWAPS) for s in seeds]
    wins = sum(d>0 for d in diff)
    print("I specificity",round(mean(diff),7),wins,mean(diff)>=.03 and wins>=14)
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect",type=Path)
    parser.add_argument("--report",type=Path,default=ROOT)
    parser.add_argument("--jobs",type=int,default=4)
    args = parser.parse_args()
    base = args.collect or args.report
    commands = [(*PREFIX,s,d) for s,d in product(TEST,(0,1))]
    if args.collect:
        collect(base,commands,args.jobs)
    report(verify(read(base,commands),TEST,ARMS))


if __name__=="__main__":
    main()
