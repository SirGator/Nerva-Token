"""Equal-size lessons for fixed-topology direct graphs."""
from dataclasses import replace
from .tasks import ALPHABET, KINDS, permute

BATCH = 24
INDIRECT = ("twin", "late", "paired")


def batches(world, domain, passes, *, style="contrast", reverse=None, split="train"):
    """One pass presents every ordered name pair. Each batch contains 24 sequences."""
    if style not in ("mixed", "contrast", "staged", "direct", "separate",
                     "paced", "even", *INDIRECT) or passes <= 0:
        raise ValueError("invalid curriculum")
    if style == "even" and (passes % 4 or split != "train"):
        raise ValueError("even requires four equal quarters of training")
    if style in INDIRECT and (passes % (6 if style == "paired" else 8) or split != "train"):
        raise ValueError("paired indirect practice requires complete curriculum blocks")
    if reverse not in (None, "rule", "fact"):
        raise ValueError("unknown reversal")
    if split not in ("train", "practice"):
        raise ValueError("reserved evaluation set")
    roster = world.pairs(domain, split)
    kinds = ("rule", "alias") if split == "practice" else KINDS
    if style in INDIRECT:
        kinds += ("alias-fact",)
    blocks = {}
    for pair in roster:
        row = {}
        for kind in kinds:
            cases = world.block(domain, split, *pair, kind)
            is_fact = kind in ("fact", "alias-fact")
            if (reverse == "fact" and is_fact) or (reverse == "rule" and not is_fact):
                cases = tuple(replace(q, answer="21"[int(q.answer[0]) - 1] + ".") for q in cases)
            row[kind] = cases
        blocks[pair] = row
    if style in ("separate", "paced", "even", *INDIRECT) and split == "train":
        yield from interleaved(blocks, passes, world.seed, style)
        return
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


def interleaved(blocks, passes, seed, style):
    """Keep contrast groups intact and vary the name pairs within a batch."""
    for i in range(passes):
        order = permute(blocks, seed, f"presentation/{i}")
        contrast_end = 3 * passes // 4 if style == "late" else passes // 2
        if i < contrast_end:
            order += permute(blocks, seed, f"repeat/{i}")
            indices, width = slice(2, 6), 6
        else:
            indices, width = slice(None), 3
        if len(order) % width:
            raise ValueError("unbalanced name block")
        for j in range(0, len(order), width):
            kinds = KINDS if (i + j // width) % 2 == 0 else ("rule", "fact", "alias")
            if style in ("paced", "even") and i < passes // 4:
                kinds = ("rule",) * 3
            elif style in ("paced", "even") and i < passes // 2:
                kinds = ("fact", "rule", "fact")
            elif style == "even" and i < 3 * passes // 4:
                kinds = ("fact", "alias", "fact")
            elif style in INDIRECT:
                # Direct facts and rules have identical cumulative exposure
                # for each pair and cue before indirect questions begin.
                warmup = passes // {"late": 4, "paired": 6, "twin": 8}[style]
                if i < warmup:
                    kinds = ("rule",) * 4
                elif i < 3 * warmup:
                    kinds = ("fact", "rule", "fact", "fact")
                elif i < passes // 2:
                    kinds = kinds[:2] * 2
                else:
                    kinds = kinds[:2] + (("alias-fact", "alias") if kinds[0] == "rule"
                                         else ("alias", "alias-fact"))
            for k in kinds:
                yield tuple(case for pair in order[j:j + width] for case in blocks[pair][k][indices])


def settings(seed, epochs, *, core=32, rate=0.005, ticks=1, wait=2):
    import dialog_word_steps as steps
    args = steps.recipe(seed, epochs, batch=BATCH, core=core, degree=24,
                        rate=rate, ticks=ticks, alphabet=ALPHABET)
    return args + ["--response-wait", str(wait)]
