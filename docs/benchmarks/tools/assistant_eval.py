"""Grade the German suite offline. Generated Python is never executed."""
import argparse
import ast
from collections import Counter
import json
import operator
from pathlib import Path

from assistant_cases import CASES, fingerprint

BINARY = {ast.Add:operator.add, ast.Sub:operator.sub, ast.Mult:operator.mul,
          ast.FloorDiv:operator.floordiv, ast.Mod:operator.mod, ast.Div:operator.truediv}
UNARY = {ast.UAdd:operator.pos, ast.USub:operator.neg, ast.Not:operator.not_}
COMPARE = {ast.Eq:operator.eq, ast.NotEq:operator.ne, ast.Lt:operator.lt, ast.LtE:operator.le,
           ast.Gt:operator.gt, ast.GtE:operator.ge}
FUNCS = {"min":min, "max":max, "len":len, "abs":abs, "sum":sum, "sorted":sorted}
METHODS = {"lower":str.lower, "upper":str.upper, "strip":str.strip}


def check_size(value):
    if (type(value) in (str,list) and len(value)<=256
            or type(value) in (int,float,bool) and abs(value)<=10**9):
        return value
    raise ValueError("outside the arithmetic subset")


def interpret(node, x):
    """Interpret a bounded expression over plain literals and the given input."""
    def part(child):
        return interpret(child, x)
    if isinstance(node, ast.Name) and node.id == "x":
        return x
    if isinstance(node, ast.Constant):
        return check_size(node.value)
    if isinstance(node, ast.List):
        items = [part(e) for e in node.elts]
        if all(type(v) in (int,float,bool,str) for v in items):
            return check_size(items)
    if isinstance(node, ast.BinOp):
        a,b = part(node.left), part(node.right)
        if isinstance(node.op,ast.Add) and type(a) is type(b) and type(a) in (str,list):
            return check_size(a+b)
        if type(a) in (int,float) and type(b) in (int,float):
            return check_size(BINARY[type(node.op)](a,b))
    if isinstance(node, ast.UnaryOp):
        return check_size(UNARY[type(node.op)](part(node.operand)))
    if isinstance(node, ast.Compare):
        values = [part(node.left), *map(part,node.comparators)]
        return all(COMPARE[type(op)](values[i],values[i+1]) for i,op in enumerate(node.ops))
    if isinstance(node, ast.Subscript):
        value = part(node.value)
        idx = node.slice
        if isinstance(idx, ast.Slice):
            index = slice(*(None if k is None else part(k) for k in (idx.lower,idx.upper,idx.step)))
        else:
            index = part(idx)
        return check_size(value[index])
    if isinstance(node, ast.Call) and not node.keywords:
        f = node.func
        if isinstance(f, ast.Name):
            return check_size(FUNCS[f.id](*map(part,node.args)))
        if isinstance(f, ast.Attribute) and not node.args:
            return check_size(METHODS[f.attr](part(f.value)))
    raise ValueError("unsupported operation")


def unique(fields):
    result = dict(fields)
    if len(result) != len(fields):
        raise ValueError("duplicate key")
    return result


def same(a,b):
    if type(a) is not type(b):
        return False
    if type(b) is dict:
        return a.keys()==b.keys() and all(same(a[k],b[k]) for k in b)
    if type(b) is list:
        return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    return a == b


def correct(case, text):
    if case.kind == "open":
        return None
    if not isinstance(text,str) or len(text)>4096:
        return False
    text = text.strip()
    try:
        if case.kind == "json":
            return same(json.loads(text,object_pairs_hook=unique), case.answer)
        if case.kind == "expression":
            if len(text)>512 or "#" in text:
                return False
            root = ast.parse(text,mode="eval")
            if sum(1 for _ in ast.walk(root)) > 64:
                return False
            return all(same(interpret(root.body,x),y) for x,y in case.answer)
        if case.kind == "text":
            return text == case.answer
    except (ValueError,TypeError,SyntaxError,ArithmeticError,LookupError,RecursionError):
        return False
    raise ValueError("unknown case type")


def metrics(records):
    if len(records)!=len(CASES):
        raise ValueError("expected one response per case")
    wins, counts, failures = Counter(), Counter(), Counter()
    pairs = []
    for case, r in zip(CASES,records,strict=True):
        if r["key"]!=case.key or r["prompt"]!=case.prompt:
            raise ValueError(f"mismatched or reordered case {case.key}")
        if (type(r["tokens"]) is not int or not 0<=r["tokens"]<=case.limit
                or type(r["text"]) is not str
                or r["stop"] not in ("stop","length","unsupported","invalid")
                or (r["stop"]=="unsupported" and (r["text"] or r["tokens"]))
                or (r["stop"]=="length" and r["tokens"]!=case.limit)):
            raise ValueError(f"invalid record for {case.key}")
        if r["stop"] != "stop":
            failures[(case.group, r["stop"])] += 1
        if case.kind == "open":
            continue
        ok = r["stop"] not in ("unsupported","invalid") and correct(case,r["text"])
        counts[case.group] += 1
        wins[case.group] += int(ok)
        if case.group=="kontext":
            pairs.append(ok)
    return dict(by_group={k:[wins[k],n] for k,n in counts.items()},
                correct=sum(wins.values()),total=sum(counts.values()),
                context_pairs=sum(a and b for a,b in zip(pairs[::2],pairs[1::2],strict=True)),
                stops={f"{k}.{reason}":n for (k,reason),n in sorted(failures.items())})


def report(path):
    data = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique)
    if data["suite"]!=fingerprint():
        raise ValueError("changed test suite")
    print(path, data["model"], json.dumps(metrics(data["records"]),ensure_ascii=False))


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("responses",type=Path,nargs="+")
    for item in cli.parse_args().responses:
        report(item)
