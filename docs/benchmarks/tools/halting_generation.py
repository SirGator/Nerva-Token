"""Compare bounded greedy continuations using validation-selected token depths."""

import argparse
import csv
from pathlib import Path
import subprocess

from associative_write_fit import SEEDS, TEST


def verify(rows, active):
    expected = {(doc, offset) for doc in TEST for offset in range(0, 1024, 128)}
    for row in rows:
        key = (Path(row["document"]).name, int(row["offset"]))
        if key not in expected:
            raise ValueError(f"duplicate or unexpected prompt {key}")
        expected.remove(key)
        prompt, generated, full, policy, shared = (int(row[key]) for key in
            ("prompt_tokens", "generated_tokens", "full_steps", "policy_steps", "shared_head"))
        if (prompt, generated) != (48, 64) or full != 2 * (prompt + generated):
            raise ValueError(f"{key}: incorrect generation budget")
        if not prompt + generated <= policy <= full or not 0 <= shared <= generated:
            raise ValueError(f"{key}: invalid depth counts or shared prefix")
        if (not active or policy == full) and (policy != full or shared != generated
                                               or row["full_text"] != row["policy_text"]):
            raise ValueError(f"{key}: full-depth replay diverged")
    if expected:
        raise ValueError(f"missing {len(expected)} prompts")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("binary", "corpus", "fits", "policies", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    args.output.mkdir()
    with (args.output / "summary.tsv").open("w") as stream:
        fields = ("seed", "document", "offset", "prompt_tokens", "generated_tokens",
                  "full_steps", "policy_steps", "shared_head")
        writer = csv.DictWriter(stream, fieldnames=fields, delimiter="\t", lineterminator="\n",
                                extrasaction="ignore")
        writer.writeheader()
        for seed in SEEDS:
            label = f"alternating-{seed}"
            model = args.fits / f"{label}.nt"
            mask = args.policies / f"{label}.ids"
            command = [args.binary.resolve(), "--generate-token-halting", model, mask,
                       *(args.corpus / book for book in TEST)]
            raw = args.output / f"{label}.tsv"
            with raw.open("w") as output:
                subprocess.run(command, stdout=output, check=True)
            with raw.open() as output:
                rows = list(csv.DictReader(output, delimiter="\t", quoting=csv.QUOTE_NONE))
            for row in rows:
                row["document"] = Path(row["document"].strip('"')).name
            verify(rows, bool(mask.read_text().strip()))
            writer.writerows(row | {"seed": seed} for row in rows)


if __name__ == "__main__":
    main()
