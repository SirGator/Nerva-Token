import unittest

import dialog_assistant_json_position as x


class PositionStudy(unittest.TestCase):
    def test_change_only_order_of_sentences(self):
        panels = x.design()
        self.assertEqual(len(panels), 34)
        for task in x.TASKS:
            for n, ask in enumerate(x.ASKS):
                left, right = (panels[f"{task}-{n}-{side}"] for side in x.SIDES)
                for q, a, z in zip(panels["control"], left, right, strict=True):
                    self.assertEqual((q.key, q.answer), (a.key, a.answer))
                    self.assertEqual((q.key, q.answer), (z.key, z.answer))
                    self.assertEqual(
                        a.prompt.removeprefix(ask + " "), z.prompt.removesuffix(" " + ask)
                    )
        self.assertEqual(
            sum(
                q.prompt == r.prompt
                for q, r in zip(panels["control"], panels["short-0-before"], strict=True)
            ),
            12,
        )

    def test_opening_is_not_a_valid_answer(self):
        qs = x.design()["control"][:4]
        obs = [{"text": q.answer, "stop": "stop"} for q in qs]
        self.assertEqual(x.tally(qs, obs)["both_exact"], 2)
        obs[1]["stop"] = "length"
        obs[2]["text"] = "{"
        z = x.tally(qs, obs)
        self.assertEqual((z["wrong"], z["both"], z["bracket"], z["both_exact"]), (1, 1, 3, 0))
        with self.assertRaises(ValueError):
            x.tally(qs[:3], obs[:3])


if __name__ == "__main__":
    unittest.main()
