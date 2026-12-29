import math
import unittest

import dialog_teacher as t
import german_year_teacher as y


class TestTeacher(unittest.TestCase):
    def test_positions_and_ties(self):
        n,rows=t.parse("21\t52,51,2,1.3,1\t50,51,1,1.1,0\t1,1,1,0.2,0\n")
        self.assertEqual(n,21)
        info=t.summary(rows)
        self.assertEqual((info["winner"],info["frequency"],info["correct"]),(51,2,1))
        self.assertAlmostEqual(info["gap"],1/3)
        self.assertAlmostEqual(info["loss"],2.6/3)
        self.assertAlmostEqual(y.entropy("##11"),math.log(2))
        self.assertAlmostEqual(y.entropy("111"),0)

    def test_optional_cell_signals(self):
        _,data=t.parse("11\t1,5,2,2.4,1,0.979,0.999",True)
        s=t.summary(data)
        self.assertEqual((s["winner_high"],s["target_high"]),(1,0))
        for bad in ["1,1,1,0,0","1,5,2,1,1,1,0","1,1,1,0,0,nan,nan","1,1,1,0,0,2,2"]:
            with self.assertRaises(ValueError):
                t.parse("11\t"+bad,True)

    def test_end_and_predictions(self):
        for bad in ["12","0\t1,1,1,0,0","2\t0,0,1,0,0\t1,1,1,0,0",
                    "12\t50,50,1,0,0","2\t1,1,1,0,0\t1,1,1,0,0",
                    "2\t1,1,2,1,1","2\t1,2,2,0.1,1","2\t1,2,2,nan,0"]:
            with self.assertRaises(ValueError):
                t.parse(bad)


if __name__=="__main__":
    unittest.main()
