from importlib.util import find_spec
from math import nan
from unittest import TestCase, skipUnless

import numpy as np


@skipUnless(find_spec("matplotlib"),"figure checks require matplotlib")
class Curves(TestCase):
    def setUp(self):
        from recovery_study_figures import plt
        self.fig, self.ax = plt.subplots()
        self.addCleanup(plt.close,self.fig)

    def plot(self, series, **kwargs):
        from recovery_study_figures import curve
        return curve(self.ax,[0,1],series,"task","k",0,**kwargs)

    def test_equal_weight_and_unobserved_baseline(self):
        for band in (True,False):
            self.assertEqual(self.plot({2:[1.,.5],1:[1.,0.],3:[None,None]},band=band),2)
            np.testing.assert_array_equal(self.ax.lines[-1].get_ydata(),[100.,25.])
        self.assertEqual(self.plot({1:[None,None]}),0)
        self.assertTrue(np.isnan(self.ax.lines[-1].get_ydata()).all())

    def test_detect_replaced_start_even_at_the_same_total(self):
        for data in ({1:[None,.3],2:[.4,None]}, {1:[0.]}, {1:[1.,nan]}, {1:[1.,1.1]}):
            with self.assertRaises(ValueError):
                self.plot(data)

    def test_paired_contrasts_include_ineligible_and_undefined_starts(self):
        from recovery_study_figures import contrasts, plt
        data = {s:dict(d1=dict(items=x),d2=dict(wait=y),eligible=dict(acquired=s==1,learned_b=True))
                for s,x,y in [(3,None,0),(1,.2,-1536),(2,-.08,4608)]}
        chart = contrasts(data,variables=True)
        self.addCleanup(plt.close,chart)
        left, right = chart.axes
        self.assertEqual([x.get_text() for x in left.get_yticklabels()],["Mittel","1","2","3"])
        self.assertAlmostEqual(left.collections[0].get_offsets()[0,0],6.)
        self.assertAlmostEqual(right.collections[0].get_offsets()[0,0],1024.)
        self.assertTrue(any(x.get_text()=="offen" for x in left.texts))
        with self.assertRaises(ValueError):
            contrasts({1:data[1]})
