import unittest
from collections import Counter
from itertools import chain

import dialog_word_rule_rehearsal as y

m, x = y.school, y.x


def lessons(module, plan, n=120):
    schedule = m.syllabus if module is m else y.schedule
    return [
        (b, t)
        for b, (_, t) in zip(module.batches(16530, plan, n), schedule(16530, plan, n), strict=True)
    ]


class GermanLessons(unittest.TestCase):
    def test_schedule_permutations_preserve_every_trajectory(self):
        ordered = lessons(m, "steps")
        self.assertEqual([b for b, _ in ordered[:60]], x.batches(16530, "single", 120)[:60])
        self.assertEqual(Counter(t for _, t in ordered), {1: 60, 2: 20, 4: 20, 12: 20})
        self.assertEqual(Counter(ordered), Counter(lessons(m, "random")))
        self.assertEqual(Counter(lessons(m, "jump")), Counter(lessons(m, "interleave")))
        for plan in y.PLANS:
            self.assertEqual(Counter(lessons(y, plan)), Counter(ordered * 2))
        self.assertEqual(lessons(y, "mixed")[:120], lessons(m, "random"))
        self.assertEqual(lessons(y, "repeat"), lessons(m, "random") * 2)

    def test_every_answer_follows_the_latest_visible_command(self):
        cues = {x.command(v, k): v ^ k for v, k in x.DIRECTIVES}
        for plan in m.PLANS:
            seen = set()
            samples = lessons(m, plan)
            totals = Counter()
            for batch, n in samples:
                self.assertEqual(len(batch), 24)
                for i in range(0, len(batch), n):
                    rule = None
                    prior = None
                    for row in batch[i : i + n]:
                        prefix = row.prompt[:-4]
                        if prefix:
                            rule = cues[prefix]
                            if prior is not None:
                                seen.add((prior, prefix))
                            prior = prefix
                        self.assertIsNotNone(rule)
                        word = row.prompt[-4:-1:2]
                        self.assertEqual(row.answer, word[rule] + ".")
                        totals[word, rule] += 1
            self.assertEqual(set(totals.values()), {60})
            self.assertEqual(len(totals), 48)
            self.assertFalse(set(x.s.n.names(16530, x.r.HELD)) & {word for word, _ in totals})
            self.assertEqual(len(seen), 16)
        with self.assertRaises(ValueError):
            m.syllabus(16530, "wrong")

    def test_training_clock_and_vocabulary(self):
        for module, plan in [(m, "steps"), (m, "random"), (y, "mixed")]:
            batches = module.batches(16530, plan, 120)
            code, _ = module.vocabulary(batches)
            self.assertEqual(len(code.vocab), 50)
            self.assertEqual(
                {len(code.encode(c.prompt)) for c in chain.from_iterable(batches)}, {4, 15}
            )
            args = module.settings(16530, ("fast", plan))
            cycle = args[args.index("--turns") + 1]
            schedule = m.syllabus if module is m else y.schedule
            self.assertEqual(
                list(map(int, cycle.split(","))), [n for _, n in schedule(16530, plan)]
            )
            turns = ",".join(str(t) for _, t in schedule(16530, plan, 120))
            sequences = x.lex.sequence_count(batches, ["--turns", turns])
            count = (
                sum(len(code.encode(c.prompt)) + 2 for c in chain.from_iterable(batches))
                - sequences
            )
            self.assertEqual(count, 37000 * (2 if module is y else 1))

    def test_joint_is_intersection_on_identical_histories(self):
        rows = []
        for group, n, words, at, options in x.runs(16530):
            if group == "neutral":
                replies = {b: tuple(t.answer for t in x.trajectory(words, at, b)) for b in options}
                rows.append((group, n, words, at, replies))
        self.assertEqual(x.outcomes(rows)["joint"], 72)
        key = next(iter(rows[0][-1]))
        for i in (0, 72, 145):
            row = rows[i][-1]
            row[key] = row[key][:-1] + ("..",)
        c = x.outcomes(rows)
        self.assertEqual([c["neutral", j, "full"] for j in (0, 3, 15)], [71, 71, 71])
        self.assertEqual(c["joint"], 70)
        with self.assertRaises(ValueError):
            x.outcomes([rows[0], rows[0]])
