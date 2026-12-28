"""Exact enumeration without restricting a single denominator."""
import unittest
from math import log
from direct_local_distribution import LONG, MODALS, evaluate, nll


class Distribution(unittest.TestCase):
    def test_uniform_includes_all_ports_and_ties_fail(self):
        blank = (0.,)*21
        k = (LONG, 15696, 0, 0)
        data = {(*k, m): (blank, blank, blank) for m in MODALS}
        full, held, loss, mass, novel, pair, free = evaluate(data,k,.125)
        self.assertAlmostEqual(full,4/21**3)
        self.assertAlmostEqual(held,1/21**2)
        self.assertAlmostEqual(loss,log(21))
        self.assertAlmostEqual(mass,4/21)
        self.assertAlmostEqual(novel,1/21)
        self.assertFalse(pair or free)

    def test_successful_branch_depends_on_actual_modal(self):
        def port(target):
            return tuple(0. if i == target else -10000. for i in range(21))

        k = (LONG, 15696, 3, 0)
        data = {(*k,m): (port(17), port(11), port(20 if m == 16 else 0)) for m in MODALS}
        full, held, _, mass, novel, pair, free = evaluate(data,k,1)
        self.assertEqual((full,held,mass,novel,pair,free),(0,1,1,0,True,False))
        self.assertEqual(nll(port(1),0,.125),80000)


if __name__ == "__main__":
    unittest.main()
