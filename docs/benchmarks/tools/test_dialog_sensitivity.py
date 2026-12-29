import unittest

import german_sensitivity as g


class GradientPanel(unittest.TestCase):
    def setUp(self):
        self.example=dict(key="swap-test",length=5,scores=dict(intact=[50,1,1.5,0.2,2.0]))
        self.parts=["5","2","50","0.5",
                    "51,51,3,7,0,2,0","59,59,2,4,0,1,0",
                    "50,52,1,3,0,-0.5,0.1","52,50,2,2,0,-1,-0.2",
                    "0,0,2,1,0,1,0","51,51,1,1,0,1,0","59,59,2,0,0,1,0"]

    def read(self,parts):
        return g.parse("\t".join(parts),self.example,"1902","1920")

    def test_positions_end_states_and_signed_derivatives(self):
        _,record=self.read(self.parts)
        self.assertEqual(record["peak"],[3,7,0,2,0.2])
        self.assertEqual(record["changes"],[[4,1,3,0,-0.5,0.1],[3,2,2,0,-1,-0.2]])

    def test_reject_prompt_drift_and_nonfinite_results(self):
        for i,v in [(3,"0.4"),(2,"52"),(1,"3"),(0,"7"),
                    (7,"52,51,2,2,0,-1,-0.2"),(6,"51,51,1,1,0,2,0"),
                    (5,"59,59,2,nan,0,1,0"),(8,"0,0,2,1,0,1,1"),
                    (10,"59,59,2,0,1,1,0")]:
            parts=self.parts.copy()
            parts[i]=v
            with self.assertRaises(ValueError):
                self.read(parts)

    def test_normalization_cancels_when_reversing_both_targets(self):
        b=dict(scores=dict(intact=[52,1,4.0,1.0,4.9]))
        delta_a=(4.9-1.0)-(2.0-1.5)
        delta_b=(2.0-0.2)-(4.9-4.0)
        self.assertAlmostEqual(g.secant([self.example,b]),(delta_a+delta_b)/2)
