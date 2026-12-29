"""Equal-size lessons for fixed-topology direct graphs."""
from dataclasses import replace
from .tasks import ALPHABET, KINDS, permute

BATCH = 24


def batches(world, domain, passes, *, style="contrast", reverse=None, split="train"):
    """One pass presents every ordered name pair. Each batch contains 24 sequences."""
    if style not in ("mixed", "contrast", "staged", "direct") or passes <= 0:
        raise ValueError("invalid curriculum")
    if reverse not in (None, "rule", "fact"):
        raise ValueError("unknown reversal")
    if split not in ("train", "practice"):
        raise ValueError("reserved evaluation set")
    roster = world.pairs(domain, split)
    kinds = ("rule", "alias") if split == "practice" else KINDS
    blocks = {}
    for pair in roster:
        row = {}
        for kind in kinds:
            cases = world.block(domain, split, *pair, kind)
            if (reverse == "fact" and kind == "fact") or (reverse == "rule" and kind != "fact"):
                cases = tuple(replace(q, answer="21"[int(q.answer[0]) - 1] + ".") for q in cases)
            row[kind] = cases
        blocks[pair] = row
    for i in range(passes):
        for j, pair in enumerate(permute(roster, world.seed, f"presentation/{i}")):
            chosen = KINDS
            if split == "practice":
                chosen = ("rule", "alias", ("rule", "alias")[(i + j) % 2])
            elif style == "staged" and i < passes // 4:
                chosen = ("rule",) * 3
            elif style == "direct" or (style == "staged" and i < passes // 2):
                chosen = ("fact", "rule", ("fact", "rule")[(i + j) % 2])
            x = [blocks[pair][k] for k in chosen]
            if style != "mixed" and i < passes // 2:
                x = [group[2:6] * 2 for group in x]
            yield tuple(case for group in x for case in group)


def settings(seed, epochs, *, core=32, rate=0.005, ticks=1, wait=2):
    import dialog_word_steps as steps
    args = steps.recipe(seed, epochs, batch=BATCH, core=core, degree=24,
                        rate=rate, ticks=ticks, alphabet=ALPHABET)
    return args + ["--response-wait", str(wait)]
