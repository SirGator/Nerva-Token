"""Reproduce one small direct graph and compare free text with its archived answers."""

import argparse
import subprocess
from pathlib import Path

import dialog_roles as r
import dialog_word_binding as b
import dialog_word_extended as x
import dialog_word_german as g
import dialog_word_names as n
import dialog_word_steps as w

RUNS = {
    "names": ("extended", "A", 16668),
    "german": ("german", "german", 16531),
    "two": ("german", "two", 16531),
}
DATA = Path(__file__).resolve().parents[1] / "dialog-words"


def prepare(mode):
    study, arm, seed = RUNS[mode]
    archive = r.read(DATA / (study + ".json.gz"))
    (record,) = (run for run in archive["runs"] if (run["arm"], run["seed"]) == (arm, seed))
    if study == "extended":
        opts = x.settings(seed, arm)
        batches = x.batches(seed, arm)
        panel = n.panels(seed, "normal")
        probes = [n.make_group("AB", "BA", "|", "?", "bind")]
        alphabet = w.SYMBOLS
    else:
        opts = g.settings(seed, arm)
        items = g.content(seed, arm)
        batches = g.training(seed, arm, items)
        panel = g.panel(items)
        probes = [g.group(a, z, "sentence") for a, z in (("Kolu", "Lira"), ("Neli", "Luko"))]
        alphabet = g.ALPHABET
    if opts != record["settings"] or any(group not in panel["novel"] for group in probes):
        raise ValueError("the recipe changed or a demonstration name is in training")
    if list(map(w.sha, w.prepare(batches, int(opts[0])))) != [record["train"], record["plan"]]:
        raise ValueError("the training data or order changed")
    return batches, opts, panel, probes, alphabet, record


def show(binary, directory, mode, train=False, exact=False):
    batches, opts, panel, probes, alphabet, record = prepare(mode)
    wait = int(opts[opts.index("--response-wait") + 1])
    if train:
        result = w.execute(directory, binary, batches, int(opts[0]), opts, save=False)
        print("training", result["costs"])
    for filename, key in (("train.tsv", "train"), ("plan.txt", "plan")):
        if w.engines.digest(directory / filename) != record[key]:
            raise ValueError(f"{filename} does not match the recorded training")
    path = directory / "model.nvt"
    questions = b.questions(panel)
    observed = w.predict(binary, path, questions, alphabet, wait=wait)
    output = w.decode(observed, questions, alphabet)
    ref = w.decode(record["observations"][-1], questions, alphabet)
    identical = observed["sha256"] == record["final"]
    matched = sum(output[q.key] == ref[q.key] for q in questions)
    print("model", path, "--response-wait", wait)
    print("same graph", identical, "same answers", matched, "/", len(questions))
    if (identical and matched != len(questions)) or (exact and not identical):
        raise ValueError("could not reproduce the archived model and its answers")
    scores = w.score(panel["novel"], output)
    print(
        "new names",
        scores["exact"],
        "/",
        scores["n"],
        "groups",
        scores["complete"],
        "/",
        scores["groups"],
    )
    for group in probes:
        for q in group[2:6]:
            reply = subprocess.check_output(
                [binary, "complete", path, q.prompt, str(q.limit), "--response-wait", str(wait)],
                text=True,
            )
            if reply != output[q.key] + "\n":
                raise ValueError("batch and text continuation disagree")
            print(
                q.key,
                "→",
                output[q.key],
                "✓" if output[q.key] == q.answer else f"(expected {q.answer})",
            )
    return scores


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=RUNS)
    cli.add_argument("directory", type=Path)
    cli.add_argument("--binary", type=Path, default=Path("target/release/examples/neural_dialog"))
    cli.add_argument("--train", action="store_true", help="train one graph in a fresh directory")
    cli.add_argument(
        "--exact", action="store_true", help="require the reference graph's SHA256 and all answers"
    )
    args = cli.parse_args()
    show(args.binary, args.directory, args.mode, train=args.train, exact=args.exact)
