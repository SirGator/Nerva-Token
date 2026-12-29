"""Follow name prediction in the same graph over time. Prefixes are teacher-forced."""
import argparse
from collections import Counter
import math
from pathlib import Path
import subprocess
import tempfile

import dialog_lexicon as lex
import dialog_teacher as teacher
import dialog_roles as archive

base = lex.base
STEPS = (6, 12, 18)


def inputs(variant):
    return [*base.task.samples(variant), *base.task.panel()]


def capture(binary, root, variant, device):
    rows = inputs(variant)
    if (root/"train.tsv").read_text() != base.corpus(variant) or (root/"words.txt").read_text() != lex.selection():
        raise ValueError("unexpected training rows")
    lex.inventory(binary, root/"train.tsv", variant)
    words = sorted(set(x for row in rows for x in (row.name, row.prompt, row.answer)))
    ports, ids = lex.coverage.read(binary, root/"train.tsv", 256, words, lexicon="words.txt")
    names = {q.name: ids[q.name] for q in rows}
    expected = [(1+len(ids[x.prompt]), ids[x.answer]+[1]) for x in rows]
    if not all(ids[q.answer][:len(names[q.name])] == names[q.name] for q in rows):
        raise ValueError("the name is not a token prefix")
    runs = []
    with tempfile.TemporaryDirectory() as d:
        for epoch in STEPS:
            path = Path(d)/f"{epoch}.nvt"
            subprocess.run([binary, "freeze", root/"snapshots"/f"epoch-{epoch:06}.nvs", path], check=True)
            costs, scores = teacher.score(binary, path, device, (("intact", q.prompt, q.answer) for q in rows))
            for (n, labels), (m, values) in zip(expected, scores, strict=True):
                if n != m or labels != [v[0] for v in values]:
                    raise ValueError("checkpoint vocabulary differs")
            runs.append(dict(epoch=epoch, costs=costs, sha256=base.engines.digest(path), scores=scores))
            print(variant, epoch, costs, flush=True)
    return dict(binary=base.engines.digest(binary), variant=variant, device=device, names=names,
                fingerprint=base.p.fingerprint(rows), ports=[p.text.hex() for p in ports], runs=runs)


def summarize(data, reference):
    variant = reference["lexicon"]["variant"]
    rows = inputs(variant)
    names = data["names"]
    ports = [bytes.fromhex(t) for t in data["ports"]]
    digest = base.p.sha("".join(f"{i}\t{t.hex()}\n" for i, t in enumerate(ports)))
    if (data["variant"] != variant or len(ports)!=514 or digest != lex.PORTS
            or data["fingerprint"] != base.p.fingerprint(rows)
            or data["binary"] != reference["engine_sha256"]
            or data["runs"][-1]["sha256"] != reference["sha256"]):
        raise ValueError("unexpected sample, vocabulary or model")
    masks = None
    free = reference["records"][-512:]
    for epoch, run in zip(STEPS, data["runs"], strict=True):
        if run["epoch"] != epoch or min(run["costs"][x] for x in ("peak_rss_kib","elapsed_s","cpu_s"))<=0:
            raise ValueError("invalid epoch or cost")
        hits = {}
        order = []
        for i, (q, (n, values)) in enumerate(zip(rows, run["scores"], strict=True)):
            ids = names[q.name]
            labels = [r[0] for r in values]
            if (n<1 or not ids or labels[:len(ids)]!=ids or labels[-1]!=1 or min(labels[:-1])<2
                    or any(not 0<=b<514 or not 1<=rank<=514 or not math.isfinite(loss+gap)
                           or loss<0 or not 0<=gap<=loss+1e-5 for _,b,rank,loss,gap in values)
                    or b"".join(ports[j] for j in ids)!=q.name.encode()
                    or b"".join(ports[j] for j in labels)!=q.answer.encode()):
                raise ValueError("wrong prefix labels or scores")
            order.append((n, labels))
            seen = i<8064
            if epoch==STEPS[-1] and not seen:
                record=free[i-8064]
                if record["prompt"]!=q.prompt or record["ids"][0]!=values[0][1]:
                    raise ValueError("the first token differs from free inference")
            group = ("train" if seen else "held", len(q.name), len(ids))
            correct = [t==b for t,b,*_ in values]
            c = hits.setdefault(group, Counter())
            boundary=len(ids)>1 and ports[values[1][1]] in (b" ",b"[")
            c.update(n=1, first=correct[0], second=len(ids)>1 and correct[1],
                     name=all(correct[:len(ids)]), rest=all(correct[len(ids):]), all=all(correct),
                     early=boundary, early_after_hit=boundary and correct[0])
        if masks is not None and masks!=order:
            raise ValueError("different prefix lengths or labels")
        masks=order
        print(variant,epoch,run["costs"])
        for g in sorted(hits):
            print(*g,*(hits[g][k] for k in ("n","first","second","name","rest","all","early","early_after_hit")))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("baseline",type=Path)
    cli.add_argument("archive",type=Path)
    cli.add_argument("--binary",type=Path,default=Path("target/release/examples/neural_dialog"))
    cli.add_argument("--root",type=Path)
    cli.add_argument("--device",type=int)
    args=cli.parse_args()
    ref=archive.read(args.baseline)
    if args.root:
        if args.archive.exists():
            cli.error("new archive required")
        d=capture(args.binary,args.root,ref["lexicon"]["variant"],args.device)
        summarize(d,ref)
        archive.write(args.archive,d)
    else:
        summarize(archive.read(args.archive),ref)
