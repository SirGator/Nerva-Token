"""Which byte strings can be spelled with output ports that had a positive target?"""
import argparse
from dataclasses import dataclass
from pathlib import Path
import subprocess

import dialog_programs as programs


@dataclass(frozen=True)
class Port:
    prompt: int
    answer: int
    text: bytes


def parse(lines,words,*,partial=False):
    ports=[]
    for line in lines:
        if line=="--":
            break
        symbol,q,a,raw=line.split("\t")
        index=len(ports)
        value=Port(int(q),int(a),bytes.fromhex(raw))
        if (int(symbol)!=index or min(value.prompt,value.answer)<0 or
                bool(value.text)!=(index>1) or index in range(2,258) and value.text!=bytes([index-2])):
            raise ValueError("invalid vocabulary row")
        ports.append(value)
    if (len(ports)<258 or not ports[0].prompt or (ports[0].prompt<ports[1].answer if partial else ports[0].prompt!=ports[1].answer)
            or ports[0].answer or ports[1].prompt):
        raise ValueError("invalid stop or prompt coverage")
    enc={}
    for word,line in zip(words,lines,strict=True):
        ids=[int(piece) for piece in line.split(",")]
        if (not all(2<=i<len(ports) for i in ids) or
                word.encode()!=b"".join(ports[i].text for i in ids)):
            raise ValueError("irreversible encoding")
        enc[word]=ids
    return ports,enc


def read(binary,source,merges,words,separate=True,*,lexicon=None,target_prefix=None):
    cmd=[binary,"corpus",source,str(merges)]+(["--separate-spaces"] if separate else [])
    if lexicon is not None:
        cmd+=["--lexicon",lexicon]
    if target_prefix is not None:
        cmd+=["--target-prefix",target_prefix]
    cmd.append("--encode")
    queries="".join(word.encode().hex()+"\n" for word in words)
    lines=subprocess.run(cmd,input=queries,text=True,capture_output=True,check=True).stdout.splitlines()
    return parse(iter(lines),words,partial=target_prefix is not None)


def shortest(word,observed):
    """Minimum token count across all segmentations. No whitespace or code rewriting."""
    n=len(word)
    best=[0]+[None]*n
    for i in range(n):
        if best[i] is None:
            continue
        for token in observed:
            if not token:
                raise ValueError("empty token")
            if word.startswith(token,i):
                j=i+len(token)
                best[j]=min(n+1 if best[j] is None else best[j],best[i]+1)
    return best[n]


def report(ports,enc,details=False):
    positive=[p.text for p in ports if p.text and p.answer]
    transitions=sum(p.answer+p.prompt for p in ports)-ports[0].prompt
    print("pairs, transitions, targets, ports, prompt text types, answer text types",
          ports[0].prompt,transitions,sum(p.answer for p in ports),len(ports),
          sum(bool(p.text and p.prompt) for p in ports),len(positive))
    result={}
    for word,ids in enc.items():
        missing=[i for i in ids if not ports[i].answer]
        minimum=shortest(word.encode(),positive)
        if not missing and (minimum is None or minimum>len(ids)):
            raise ValueError("known spelling not reachable")
        result[word]=(len(ids),len(missing),minimum)
        if details:
            print(word,len(ids),len(missing),minimum," ".join(
                  f"{ports[i].text!r}/{ports[i].answer}" for i in ids))
    print("names, canonical, any segmentation, one token",len(result),
          sum(m==0 for n,m,d in result.values()),sum(d is not None for n,m,d in result.values()),
          sum(n==1 for n,m,d in result.values()))
    return result


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("pairs",type=Path)
    cli.add_argument("merges",type=int)
    cli.add_argument("words",nargs="*")
    cli.add_argument("--binary",type=Path,default=Path("target/release/examples/neural_dialog"))
    cli.add_argument("--join-space",action="store_true")
    cli.add_argument("--lexicon",type=Path,help="vocabulary row indices relative to the pair file")
    args=cli.parse_args()
    words=args.words or programs.NEW
    report(*read(args.binary,args.pairs,args.merges,words,not args.join_space,lexicon=args.lexicon),details=True)
