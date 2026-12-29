from dataclasses import replace
import unittest

import german_year_lessons as lessons
from german_years import Item


class GermanYearLessons(unittest.TestCase):
    def test_selects_the_annotated_occurrence_and_excludes_other_numbers(self):
        item=Item("item","1784 früher. 1700. Noch 1784 hier. Seit 1940","Warum?","1784")
        a={"text":[" 1784 "],"answer_start":[item.context.rfind("1784")-1]}
        self.assertEqual(lessons.span(item,a),". Noch 1784 hier. Seit")
        with self.assertRaises(ValueError):
            lessons.span(replace(item,year="1657"),a)
        with self.assertRaises(ValueError):
            lessons.span(item,dict(text=["1784"],answer_start=[2]))

    def test_ends_and_window(self):
        for text in ("1901","1901"+" "*70+"b","a"*70+"1901"):
            excerpt=lessons.span(Item("k",text,"q","1901"),
                         dict(text=["1901"],answer_start=[text.index("1901")]))
            self.assertLessEqual(len(excerpt),68)
            self.assertIn("1901",excerpt)
            self.assertNotIn("b",excerpt)

    def test_budget_is_paired_row_by_row(self):
        for order in lessons.ORDERS:
            plan=lessons.schedule(order)
            self.assertEqual(lessons.budget(plan),(73160,4576))
            plan[-1]=[(1,296)]
            with self.assertRaises(ValueError):
                lessons.budget(plan)
        with self.assertRaises(ValueError):
            lessons.schedule("changed")

    def test_short_only_first_half(self):
        for plan in lessons.schedule("staged")[:8]:
            self.assertEqual(plan,[(0,lessons.N_SHORT)])
        for plan in lessons.schedule("mixed"):
            self.assertGreater(max(b for _,b in plan),lessons.BRIDGE)
        self.assertEqual(lessons.recipe(16462)[7],16462)


if __name__=="__main__":
    unittest.main()
