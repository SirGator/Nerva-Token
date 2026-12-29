import unittest
from collections import Counter
from itertools import chain, product

import dialog_word_binding as b
import dialog_word_category_bridge as t
import dialog_word_category_pairs as p
import dialog_word_german as g
import dialog_word_worlds as u


class ContextTest(unittest.TestCase):
    def test_paired_worlds(self):
        for role in p.ROLES:
            x, y = [p.group("AB", "DC", role, w) for w in u.WORLDS]
            self.assertEqual([q.prompt for q in x], [q.prompt for q in y])
            for i, (l, r) in enumerate(zip(x, y, strict=True)):
                cue = l.prompt[2 if i % 2 == 0 else 6]
                self.assertEqual(l.answer != r.answer, cue in "MN")
                self.assertEqual(l.answer, "1." if cue in "XM" else "2.")

    def test_controls_identical_and_no_name_leak(self):
        sets = [u.content(16530, w) for w in u.WORLDS]
        hidden = {block[0].prompt[:2] for block in sets[0]["single-new"]}
        for study, arms in ((u, u.ARMS), (p, p.ARMS)):
            parts = [study.content(16530, w) for w in u.WORLDS]
            for arm in arms:
                a, z = [study.batches(16530, arm, o) for o in parts]
                self.assertEqual((len(a), len(z)), (4896, 4896))
                self.assertTrue(
                    all(
                        x.prompt == y.prompt and all(s not in x.prompt for s in hidden)
                        for x, y in zip(chain.from_iterable(a), chain.from_iterable(z), strict=True)
                    )
                )
                self.assertEqual(a == z, arm in ("control", "known"))

    def test_equal_counts_and_held_category_pairs(self):
        items = p.content(16530, "12")
        self.assertEqual(items["T-new"], u.content(16530, "12")["secondary-new"])
        x, z = [p.batches(16530, name, items) for name in ("cross", "together")]
        for col in (2, 6):

            def counts(plan, col=col):
                return Counter(
                    (r.prompt[:2], r.prompt[4:6], r.prompt[col], r.prompt[-2:])
                    for r in chain.from_iterable(plan)
                )

            self.assertEqual(counts(x), counts(z))
        # T contains M or N at both positions, excluded in cross.
        self.assertFalse(
            any(c.prompt[2] in "MN" and c.prompt[6] in "MN" for c in chain.from_iterable(x))
        )
        self.assertTrue(
            any(c.prompt[2] in "MN" and c.prompt[6] in "MN" for c in chain.from_iterable(z))
        )

    def test_bridge_has_no_joint_exposure_or_hidden_names(self):
        items = p.content(16530, "12")
        plan = t.batches(16530, "third", items)
        seen = set(chain.from_iterable(plan[2448:]))
        self.assertEqual(len(seen), 3 * 306 * 8)
        self.assertFalse(seen.intersection(chain.from_iterable(items["T-train"])))
        self.assertIn(
            items["T-train"][0][0], set(chain.from_iterable(t.batches(16530, "complete", items)))
        )
        for mode in ("shuffle", "no-write", "early", "late"):
            self.assertEqual(Counter(t.batches(16530, mode, items)), Counter(plan))
        paired = t.batches(16530, "paired", items)
        self.assertEqual(Counter(chain.from_iterable(paired)), Counter(chain.from_iterable(plan)))
        for block in paired[2448:]:
            self.assertEqual(len({(q.prompt[:2], q.prompt[4:6]) for q in block}), 1)
            self.assertEqual(len({q.prompt for q in block}), 24)

    def test_ambiguity_and_counterfactual_limits(self):
        for l, r in product(["1.", "2.", "??"], repeat=2):
            q = u.w.Case("M?", "1.")
            target = u.w.Case("M?", "2.")
            d = u.outcomes([[q]], [[target]], {"M?": l}, {"M?": r})
            self.assertEqual(d["correct"], (l == "1.") + (r == "2."))
            self.assertEqual(d["exact_both"], l == "1." and r == "2.")
            self.assertEqual(d["same"], l == r)
            hidden = [[u.w.Case("?AB", "..")]]
            s = u.outcomes(hidden, hidden, {"?AB": l}, {"?AB": r})
            self.assertEqual((s["cases"], s["hits"]), (4, (l != "??") + (r != "??")))
        with self.assertRaises(ValueError):
            u.outcomes([[q]], [[u.w.Case("N?", "2.")]], {}, {})

    def test_german_matched_prompts(self):
        self.assertEqual(len(g.ALPHABET), len(set(g.ALPHABET)))
        a = g.group("Neli", "Luko", "sentence")
        self.assertEqual(
            (a[2].prompt, a[2].answer), ("Neli ist ein Hund. Luko ist ein Wolf. Neli ", "bellt.")
        )
        self.assertEqual(a[3].answer, "heult.")
        self.assertEqual(a[4].answer, "heult.")
        for mode in g.ARMS:
            samples = g.content(16530, mode)
            prompts = b.questions(g.panel(samples))
            self.assertEqual(len(prompts), len({z.prompt for z in prompts}))
            self.assertEqual({len(z.answer) for z in prompts}, {6})
            self.assertFalse(set("".join(z.prompt + z.answer for z in prompts)) - set(g.ALPHABET))
            self.assertEqual(len({len(x.prompt) for x in chain.from_iterable(samples["novel"])}), 1)
