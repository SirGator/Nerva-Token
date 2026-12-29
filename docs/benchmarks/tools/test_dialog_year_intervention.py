from unittest import TestCase

import dialog_year_intervention as e


class Intervention(TestCase):
    def test_factorial(self):
        new=(0.5,-0.5,2.0)
        old=(0.75,-1.,3.0)
        self.assertEqual(len(set(tuple(e.blend(k,new,old)) for k in e.MASKS)),8)
        self.assertEqual(e.blend("100",new,old),[0.75,-0.5,2.0])
        self.assertEqual(e.blend("011",new,old),[0.5,-1.,3.0])
        with self.assertRaises(ValueError):
            e.blend("01",new,old)

    def test_each_wrong_step_breaks_a_sequence(self):
        data=[[10,*(2+ord(x) for x in c.year),1,0.] for c in e.cases()]
        prior=e.summary(data)
        self.assertEqual(prior["train"]["exact"],3520)
        self.assertTrue(all(prior[k]["exact"]==220 for k in e.y.PROMPTS))
        new=[row[:] for row in data]
        for j in range(5):
            new[j][1+j]=100
        scores=e.summary(new,data)["train"]
        self.assertEqual((scores["exact"],scores["correct"],scores["lost"]),(3515,17595,5))
        self.assertEqual(e.summary(data,new)["train"]["gained"],5)
        new[-1][0]+=1
        with self.assertRaises(ValueError):
            e.summary(new,data)
        with self.assertRaises(ValueError):
            e.summary(data[:-1])
