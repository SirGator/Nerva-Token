from unittest import TestCase
from pathlib import Path

from recovery.assessment import linked, read_diagnostics, retrieval_scores, returns, verify_retrieval
from recovery.contrasts import final_names, retrieval, variants
from recovery.frozen import Request
from recovery.score import panel
from recovery.tasks import World


class Contrasts(TestCase):
    def test_published_retrieval_controls_and_same_lost_ids(self):
        src = Path(__file__).resolve().parents[1] / "recovery/retrieval-development.json.gz"
        data = read_diagnostics([src])[18001]
        pair = data["retrieval"]
        verify_retrieval(pair)
        a = retrieval_scores(pair,"A","native")["new-rule"]
        b = retrieval_scores(pair,"AB","native")["new-rule"]
        gate = retrieval_scores(pair,"AB","gate")["new-rule"]
        counts = returns(a.items, b.items, gate.items)
        self.assertEqual((counts["lost"],counts["returned"],counts["collateral"]),(357,58,8))
        self.assertEqual(returns(a.groups,b.groups,gate.groups)["final"],0)
        wrong = linked(data["reconstruction"],"AB","contradiction")
        self.assertEqual((len(wrong),sum(wrong.values())),(448,0))
        pair["12"]["observations"]["A"]["sham"]["outputs"] = ""
        with self.assertRaises(ValueError):
            verify_retrieval(pair)

    def test_absence_controls_hide_which_of_two_targets_was_requested(self):
        for m in ("12", "21"):
            w = World(18001, m)
            rows = variants(w, "valid")
            for label, cases in rows.items():
                for a,b in zip(cases[::2],cases[1::2],strict=True):
                    self.assertEqual(a.index ^ 1,b.index)
                    if label in ("no-link", "unrelated", "contradiction"):
                        self.assertEqual(a.prompt,b.prompt)
                        if a.index in (2,4):
                            self.assertNotEqual(a.answer,b.answer)
                    elif label in ("chain", "alias"):
                        self.assertNotEqual(a.prompt,b.prompt)
                        if a.index in (2,4):
                            self.assertNotEqual(a.answer,b.answer)
            for x,y in zip(rows["cross-AB"], rows["cross-BA"],strict=True):
                self.assertEqual(x.answer == y.answer, m=="12")
                self.assertNotEqual(x.prompt,y.prompt)

    def test_context_is_unscored_has_equal_length_and_never_gives_a_label(self):
        w = World(18002, "21")
        cases = panel(w, "A", "test")
        for requests in zip(*(retrieval(w, cases, label)
                              for label in ("matching","foreign","filler")),strict=True):
            self.assertEqual(len({len(r.context) for r in requests}),1)
            for r in requests:
                self.assertTrue(set(r.context).isdisjoint("12."))
                self.assertTrue(r.wire().startswith("drive\t"))
                self.assertIn("\ncarry\t", r.wire())
                self.assertEqual(r.ticks, len(r.prefix)+len(r.context)+3)
        for bad in (dict(prefix=""), dict(prefix="Z"), dict(prefix="AB",pause=-1),
                    dict(prefix="AB",cut="unsupported")):
            with self.assertRaises(ValueError):
                Request(**bad)

    def test_new_roster_for_the_final_relearning_check(self):
        w = World(18002, "12", rotate=True)
        for d in ("A","new"):
            cases = final_names(w,d,"test")
            self.assertEqual(len(cases),896)
            self.assertEqual(len(set(x.prompt for x in cases)),896)
            self.assertTrue(all(x.left[0]==x.left[1] and x.right[0]==x.right[1] for x in cases))
            self.assertEqual({q.answer for q in cases},{"1.","2."})
