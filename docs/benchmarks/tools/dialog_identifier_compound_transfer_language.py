"""Transfer arithmetic expressions to new German wording with the name in the request."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import dialog_identifier_compound_reference as ref

x = ref.x
p = x.p
PANEL = "455f724516436f08a9fcb9a3315018e2d09c68f7fe2e52e89f3616106698f8f6"
FORMS = (
    "Bitte nur einen Python-Ausdruck, ohne Zuweisung und ohne Markdown. ",
    " Antworte mit dem Python-Ausdruck, ohne Zuweisung und ohne Markdown.",
)


def phrase(v, n, j, style):
    if style == 0:
        body = (
            f"Wie addiere ich {n} zu {v}?",
            f"Wie ziehe ich {n} von {v} ab?",
            f"Wie berechne ich das {n}-Fache von {v}?",
            f"Wie teile ich {v} durch {n} mit Abrundung auf eine ganze Zahl?",
            f"Wie ermittle ich den Rest, wenn ich {v} durch {n} teile?",
            f"Wie prüfe ich, ob {v} größer als {n} ist?",
            f"Wie prüfe ich, ob {v} kleiner als {n} ist?",
            f"Wie lese ich aus der Liste {v} den Eintrag mit dem Index {n}?",
        )[j]
        return FORMS[0] + body
    if style == 1:
        body = (
            f"Ich brauche die Summe aus {v} und {n}.",
            f"Ich möchte von {v} die Zahl {n} abziehen.",
            f"Ich möchte {v} mit {n} multiplizieren.",
            f"Ich brauche das Ergebnis der Ganzzahldivision von {v} durch {n}.",
            f"Ich brauche {v} modulo {n}.",
            f"Ich will testen, ob {v} über {n} liegt.",
            f"Ich will testen, ob {v} unter {n} liegt.",
            f"Ich möchte bei {v} auf den Listenindex {n} zugreifen.",
        )[j]
        return body + FORMS[1]
    raise ValueError("unrecognized style")


def generate():
    for index, pair in enumerate(x.pairs(True)):
        op = (index + 3) % 8
        n = (5 * index + 2 * op + 5) % 9 + 1
        for style in range(2):
            for direction, (a, b) in enumerate((pair, pair[::-1])):
                name = a + "_" + b
                yield p.Program(
                    f"natural-{index}-{style}-{direction}",
                    phrase(name, n, op, style),
                    "fresh",
                    name,
                    p.OPS[op],
                    n,
                )


def items():
    rows = list(generate())
    if p.fingerprint(rows) != PANEL or len({q.prompt for q in rows}) != 96:
        raise ValueError("changed natural language panel")
    return rows


def check_split():
    cases = items()
    other = [*x.cases(), *x.base.prompts(), *x.samples("terminal"), *x.samples("late")]
    if {q.answer for q in cases} & {q.answer for q in other} or {q.prompt for q in cases} & {
        q.prompt for q in other
    }:
        raise ValueError("unexpected question or answer overlap")


def measure(records):
    counts, hits = ref.measure(records, questions=items())
    return style_labels(counts), hits


def style_labels(counts):
    for k in ("strict", "markdown_allowed"):
        counts[k + "_question"] = counts.pop(k + "_terminal")
        counts[k + "_statement"] = counts.pop(k + "_late")
    return counts


def report(result):
    counts, _ = ref.audit(result, questions=items())
    print("qwen", dict(style_labels(counts)))
    print(
        "reference s cpu_s peak_kib", *(result[k] for k in ("elapsed_s", "cpu_s", "peak_rss_kib"))
    )


def run(root, port):
    if not 1024 <= port <= 65535:
        raise ValueError("invalid server port")
    result = ref.engines.reference(SimpleNamespace(root=root, port=port), items())
    result["panel"] = PANEL
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--root", type=Path)
    cli.add_argument("--port", default=18973, type=int)
    args = cli.parse_args()
    check_split()
    if args.root:
        if args.archive.exists():
            cli.error("specify a fresh archive")
        data = run(args.root, args.port)
        report(data)
        x.r.write(args.archive, data)
    else:
        report(x.r.read(args.archive))
