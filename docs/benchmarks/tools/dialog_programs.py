"""Controlled German programming prompts. Only dialogue graph outputs enter the score."""
import ast
from collections import Counter
from dataclasses import dataclass
import hashlib
import itertools
import re
import tokenize
from io import StringIO

from assistant_cases import CASES

NAMES="x y n k i p preis wert gesamt betrag hoehe laenge summe zeit rest seite".split()
NEW="anzahl breite drehzahl stunden grad seitenzahl distanz netto".split()
OPS=("+","-","*","//","%",">","<","[]")
FRAMES=[
    ("Bitte in Python.","Gib nur den Ausdruck aus."),
    ("Ich nutze Python.","Eine Zeile genügt."),
    ("Verwende Python.","Antworte nur mit dem Ausdruck."),
]
ORDERS=[(0,1,2),(1,2,0),(2,0,1)]
UNSEEN=[(0,2,1),(2,1,0),(1,0,2)]
GROUPS=("combination","permutation","paraphrase","identifier","digits")


def requests(x,n):
    # Three distinct formulations in training. The fourth remains unseen.
    return [
        (f"Addiere {n} zu {x}.",f"Erhöhe {x} um {n}.",f"Ich brauche {x} plus {n}.",
         f"Wie addiere ich zu {x} die Zahl {n}?"),
        (f"Subtrahiere {n} von {x}.",f"Verringere {x} um {n}.",f"Ich brauche {x} minus {n}.",
         f"Wie ziehe ich von {x} die Zahl {n} ab?"),
        (f"Multipliziere {x} mit {n}.",f"Bilde das Produkt aus {x} und {n}.",f"Ich brauche {x} mal {n}.",
         f"Wie multipliziere ich {x} mit der Zahl {n}?"),
        (f"Dividiere {x} ganzzahlig durch {n}.",f"Teile {x} durch {n} und runde ab.",
         f"Ich brauche die Ganzzahldivision von {x} durch {n}.",
         f"Wie teile ich {x} ganzzahlig durch die Zahl {n}?"),
        (f"Berechne {x} modulo {n}.",f"Bestimme den Rest von {x} geteilt durch {n}.",
         f"Ich brauche den Divisionsrest von {x} durch {n}.",
         f"Wie erhalte ich den Rest bei der Division von {x} durch {n}?"),
        (f"Prüfe, ob {x} größer als {n} ist.",f"Ist {x} größer als {n}?",
         f"Teste, ob {x} über {n} liegt.",f"Wie prüfe ich, ob der Wert von {x} größer als {n} ist?"),
        (f"Prüfe, ob {x} kleiner als {n} ist.",f"Ist {x} kleiner als {n}?",
         f"Teste, ob {x} unter {n} liegt.",f"Wie prüfe ich, ob der Wert von {x} kleiner als {n} ist?"),
        (f"Lies aus {x} das Element mit Index {n}.",f"Nimm den Eintrag mit Index {n} aus {x}.",
         f"Ich brauche das Element von {x} am Index {n}.",
         f"Wie greife ich in der Liste {x} auf Index {n} zu?"),
    ]


@dataclass(frozen=True)
class Program:
    key:str
    prompt:str
    group:str
    name:str
    op:str
    n:int
    limit:int=32

    @property
    def answer(self):
        if self.op=="[]":
            return f"{self.name}[{self.n}]"
        return f"{self.name} {self.op} {self.n}"


def held(i,n):
    return n in (1+i%9,1+(i+4)%9)


def render(x,n,operation,style,order):
    header,ending=FRAMES[style]
    sentences=[header,requests(x,n)[operation][style],ending]
    return " ".join(sentences[i] for i in order)


# All double-digit operands in the original five-group development panel
# remain absent, including when paired with other names or operators.
RESERVED_NUMBERS=frozenset({12,13,14,21,22,30,31,39,40,48,49,56,57,58,65,67,74,75,76,83,84,85,92,93})


def samples(varied,*,width=False):
    if width and not varied:
        raise ValueError("the width study uses sentence rotations")
    for i,x in enumerate(NAMES):
        for n in range(1,10):
            if held(i,n):
                continue
            for j,op in enumerate(OPS):
                for style in range(3):
                    for rep in range(3):
                        order=ORDERS[rep if varied else 0]
                        operand=n
                        if width and rep==(i+n+j+style)%3:
                            candidates=[10*n+u for u in range(10) if 10*n+u not in RESERVED_NUMBERS]
                            operand=candidates[(i*24+j*3+style)%len(candidates)]
                        prompt=render(x,operand,j,style,order)
                        yield Program(f"train-{i}-{n}-{j}-{style}-{rep}",prompt,"train",x,op,operand)


def panel():
    for i,x in enumerate(NAMES):
        for n in range(1,10):
            if not held(i,n):
                continue
            for j,op in enumerate(OPS):
                style=(i+2*n+j)%3
                for group,order in [("combination",ORDERS[0]),("permutation",UNSEEN[(2*i+n+j)%3])]:
                    yield Program(f"{group}-{i}-{n}-{j}",render(x,n,j,style,order),group,x,op,n)
                prompt=f"{requests(x,n)[j][3]} Nur ein Python-Ausdruck, bitte."
                yield Program(f"paraphrase-{i}-{n}-{j}",prompt,"paraphrase",x,op,n)
                m=10+(7*i+11*n)%89
                yield Program(f"digits-{i}-{n}-{j}",render(x,m,j,style,ORDERS[0]),"digits",x,op,m)
    for i,x in enumerate(NEW):
        for n in (1,3,6,9):
            for j,op in enumerate(OPS):
                yield Program(f"identifier-{i}-{n}-{j}",render(x,n,j,(i+2*n+j)%3,ORDERS[0]),"identifier",x,op,n)


def subset(cases):
    # Shared 160-case CPU comparison, balanced across operations and all five tests.
    for group,op in itertools.product(GROUPS,OPS):
        selected=[c for c in cases if (c.group,c.op)==(group,op)]
        yield from sorted(selected,key=lambda c:sha("NERVA-program-1/"+c.key))[:4]


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def fingerprint(cases):
    return sha("".join(f"{c.key}\t{c.prompt}\t{c.answer}\n" for c in cases))


def source(varied,*,width=False):
    data=list(samples(varied,width=width))
    unseen=list(panel())
    if (len(data)!=8064 or len(set(c.prompt for c in data))!= (8064 if varied else 2688)
            or len(set(c.prompt for c in unseen))!=len(unseen) or len(unseen)!=1280
            or not {c.prompt for c in data}.isdisjoint(c.prompt for c in [*unseen,*CASES])
            or not {c.answer for c in data}.isdisjoint(c.answer for c in unseen)):
        raise ValueError("unexpected data overlap")
    return "".join(f"{c.prompt}\t{c.answer}\n" for c in data)


def corpus(variant):
    if variant=="width":
        return source(True,width=True)
    if variant not in ("fixed","varied"):
        raise ValueError("unexpected corpus")
    return source(variant=="varied")


def write(root,variant):
    if variant not in ("fixed","varied","width"):
        raise ValueError("unexpected corpus")
    root.mkdir(exist_ok=True,parents=True)
    file=root/"train.tsv"
    data=corpus(variant)
    with file.open("x",encoding="utf-8") as f:
        f.write(data)
    return sha(data)


# Parse one expression only. Never compile, evaluate, call or import generated code.
OPS_BY_AST={ast.Add:"+",ast.Sub:"-",ast.Mult:"*",ast.FloorDiv:"//",ast.Mod:"%",
            ast.Gt:">",ast.Lt:"<"}


def parts(text):
    value=text.strip()
    if not value or len(value)>128 or not value.isascii():
        return None
    try:
        if any(t.type==tokenize.COMMENT for t in tokenize.generate_tokens(StringIO(value).readline)):
            return None
        node=ast.parse(value,mode="eval").body
    except (SyntaxError,ValueError,RecursionError,tokenize.TokenError):
        return None
    if isinstance(node,ast.Subscript):
        a,b,op=node.value,node.slice,"[]"
    elif isinstance(node,ast.BinOp):
        a,b,op=node.left,node.right,OPS_BY_AST.get(type(node.op))
    elif isinstance(node,ast.Compare) and len(node.ops)==1:
        a,b,op=node.left,node.comparators[0],OPS_BY_AST.get(type(node.ops[0]))
    else:
        return None
    if op is None:
        return None
    if isinstance(b,ast.Name) and op in ("+","*",">","<"):
        a,b=b,a
        op={"<":">",">":"<"}.get(op,op)
    if isinstance(a,ast.Name) and isinstance(b,ast.Constant) and type(b.value) is int:
        return a.id,op,b.value
    return None


def markdown_only(text):
    """Secondary diagnosis only. Remove one complete Markdown wrapper, never statements."""
    s=text.strip()
    m=re.fullmatch(r"`([^`\r\n]+)`|```(?:python|py)?[ \t]*\r?\n([^`]+)\r?\n```",s,re.IGNORECASE)
    return parts(m.group(1) or m.group(2)) if m else None


def grade(case,row):
    if (row["key"],row["prompt"])!=(case.key,case.prompt) or not 1<=row["tokens"]<=case.limit:
        raise ValueError("wrong test case or output length")
    if row["stop"] not in ("stop","length","invalid"):
        raise ValueError("unexpected stop")
    actual=parts(row["text"]) if row["stop"]=="stop" else None
    result=Counter(total=1)
    if actual is not None:
        result.update(parsed=1,name=int(actual[0]==case.name),op=int(actual[1]==case.op),
                      number=int(actual[2]==case.n),exact=int(row["text"]==case.answer),
                      correct=int(actual==(case.name,case.op,case.n)))
    elif row["stop"]=="stop" and markdown_only(row["text"])==(case.name,case.op,case.n):
        result.update(format_only=1)
    result.update([row["stop"]])
    return result
