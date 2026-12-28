"""Selection depends on the matched reference and fixed release control."""
import contextlib
import io
from itertools import product
import unittest

from direct_source_peak import BASE, GRID, assess, setup


class SourcePeak(unittest.TestCase):
    def test_require_both_comparisons_and_all_selection_graphs(self):
        arms, seeds, titles, _ = setup(None)
        losses = {a: dict.fromkeys(product(seeds,titles),3.25) for a in arms}

        def decision():
            with contextlib.redirect_stdout(io.StringIO()):
                return assess(losses,seeds,titles)

        self.assertEqual(len(GRID),9)
        self.assertEqual(decision(), ((0,-.5),False))
        key = (2,-2.5)
        losses[key] = dict.fromkeys(losses[BASE],3.2)
        self.assertEqual(decision(), (key,True))
        losses[2,0] = dict.fromkeys(losses[key],3.21)
        self.assertEqual(decision(), (key,False))
        losses[2,0] = losses[BASE]
        for b in titles:
            losses[key][seeds[1],b] = 3.25
        self.assertEqual(decision(), (key,False))
        self.assertEqual(setup(key)[0], (key,BASE,(2,0)))
        self.assertFalse(set(setup(key)[1]) & set(seeds))
        with self.assertRaises(ValueError):
            setup(BASE)


if __name__=="__main__":
    unittest.main()
