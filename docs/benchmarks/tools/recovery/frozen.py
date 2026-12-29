"""Independent, unmasked CPU readouts and controlled interventions on exported graphs."""
from dataclasses import dataclass
from io import BytesIO
import subprocess
from tempfile import TemporaryFile
import time

from assistant_run import digest, finish
from dialog_word_steps import sha
from .score import questions
from .tasks import ALPHABET


@dataclass(frozen=True)
class Request:
    prefix: str
    suffix: str = ""
    pause: int = 0
    cut: str = "intact"
    wait: int = 2
    # Carry exactly one unscored context, never a response from another evaluation.
    context: str = ""

    def __post_init__(self):
        if (not self.prefix + self.suffix or self.cut not in ("intact", "cells", "traces", "empty")
                or min(self.wait, self.pause) < 0
                or not set(self.prefix + self.suffix + self.context) <= set(ALPHABET)):
            raise ValueError("invalid plain-stream request")

    @property
    def ticks(self):
        return len(self.context + self.prefix + self.suffix) + self.pause + self.wait + 1

    def wire(self):
        start = "new"
        if self.context:
            start = drive(self.context) + "carry"
        return (f"{start}\t{self.prefix.encode().hex()}\t{self.pause}\t{self.cut}\t"
                f"{self.suffix.encode().hex()}\t{self.wait}\n")


def drive(prefix, pause=0, suffix=""):
    return f"drive\t{prefix.encode().hex()}\t{pause}\tintact\t{suffix.encode().hex()}\t0\n"


def invoke(binary, model, mode, opts, data):
    with TemporaryFile() as inp, TemporaryFile() as out:
        inp.write(data.encode("ascii"))
        inp.seek(0)
        started = time.monotonic()
        with subprocess.Popen([binary, "recovery", model, mode, *opts], stdin=inp, stdout=out) as p:
            cost = finish(p, started)
        out.seek(0)
        return out.read(), cost


def graph(binary, model):
    lines, _ = invoke(binary, model, "graph", (), "")
    cells, edges, gate = {}, {}, None
    for line in lines.decode().splitlines():
        kind, *data = line.split()
        match kind:
            case "gate":
                gate = tuple(map(float, data))
            case "cell":
                i, layer, sign, bias, memory = data
                cells[int(i)] = (layer, int(sign), float(bias), float(memory))
            case "edge":
                i, a, b, weight = data
                edges[int(i)] = (int(a), int(b), float(weight))
            case _:
                raise ValueError("unexpected topology data")
    if (not gate or len(cells) != 78 or len(edges) != 1557
            or sum(v[0] == "core" for v in cells.values()) != 32
            or len(cells) + len(edges) + 1 != len(lines.splitlines())):
        raise ValueError("unexpected graph")
    return dict(gate=gate, cells=cells, edges=edges)


def run(binary, model, cases, *, requests=None, opts=(), donor=None, groups=None,
        prelude="", states=False):
    """No target is passed into a scored request. The optional prefix is drive-only."""
    if requests is None:
        requests = [Request(q.prompt) for q in cases]
    if (len(cases) != len(requests) or not cases
            or any(not row.startswith("drive\t") for row in prelude.splitlines())):
        raise ValueError("inconsistent readout")
    mode = "states" if states else "answers"
    data = prelude + "".join(x.wire() for x in requests)
    if donor is not None and (not groups or opts):
        raise ValueError("restoration requires named parameters and a donor alone")
    args = ("--restore", donor, groups) if donor else opts
    lines, cost = invoke(binary, model, mode, args, data)
    features = None
    if states:
        import numpy as np
        mat = np.loadtxt(BytesIO(lines), dtype=np.float32, ndmin=2)
        n = len(ALPHABET)
        if mat.shape != (len(requests), 3 + 2*n + 78) or not np.isfinite(mat).all():
            raise ValueError("unexpected signal width or nonfinite observation")
        features = (mat[:, 3:3+n], mat[:, 3+n:3+2*n], mat[:, 3+2*n:])
        rows = mat[:, :3].astype(int).tolist()
        for j, scores in enumerate(features[:2]):
            if not (scores.max(axis=1) == scores[np.arange(len(cases)), mat[:, 1+j].astype(int)]).all():
                raise ValueError("emitted token is not maximal")
    else:
        rows = [list(map(int, row.split())) for row in lines.splitlines()]
    result = []
    for req, (ticks, a, b) in zip(requests, rows, strict=True):
        if req.ticks != ticks or not (0 <= a < len(ALPHABET) and 0 <= b < len(ALPHABET)):
            raise ValueError("inconsistent tick or token count")
        result.append(ALPHABET[a] + ALPHABET[b])
    record = dict(sha256=digest(model), engine=digest(binary), questions=questions(cases),
                  requests=sha(data), opts=list(opts), outputs="".join(result), **cost)
    if donor:
        record.update(donor=digest(donor), groups=groups)
    return (record, features) if states else record
