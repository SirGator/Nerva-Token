import unittest

import dialog_assistant_json_signal as j


class StructureTest(unittest.TestCase):
    def test_strict_schema(self):
        for text in [
            "null",
            '["Lina",true]',
            '["Lina","1"]',
            '["Lina",1.0]',
            '["Lina",1,2]',
            '{"name":"Lina","nr":1}',
            '"x"',
        ]:
            self.assertIsNone(j.extract(text, "["))
        for text in [
            '{"name":"Lina","nr":1,"nr":1}',
            '{"name":"Lina","nr":1,"n":1}',
            '{"name":true,"nr":3}',
            '{"name":"Lina","nr":[]}',
            '["Lina",1]',
        ]:
            self.assertIsNone(j.extract(text, "{"))
        self.assertEqual(j.extract('{"nr":1,"name":"Lina"}', "{"), ("Lina", 1))
        self.assertEqual(j.extract('["Lina",1]', "["), ("Lina", 1))

    def test_intervention_on_bracket_only_through_second_token(self):
        rows = list(j.design())
        self.assertEqual(len(rows), 192)
        for k, (_, q, alt) in enumerate(rows):
            self.assertEqual(q.prompt, alt.prompt)
            self.assertEqual(q.answer, rows[k ^ 1][2].answer)
            self.assertEqual(q.answer[1], alt.answer[1])
            self.assertNotEqual(q.answer[0], alt.answer[0])

    def test_name_and_number_can_fail_independently(self):
        q = next(j.design())[1]
        ok = {"stop": "stop", "text": q.answer}
        self.assertEqual(j.fields(q, ok)["right"], 1)
        self.assertEqual(j.fields(q, {**ok, "stop": "length"})["right"], 0)
        name = j.fields(q, {"stop": "stop", "text": '["Anton",1]'})
        self.assertEqual((name["shape"], name["name"], name["number"], name["right"]), (1, 0, 1, 0))
        num = j.fields(q, {"stop": "stop", "text": '["Lina",2]'})
        self.assertEqual((num["shape"], num["name"], num["number"], num["right"]), (1, 1, 0, 0))


if __name__ == "__main__":
    unittest.main()
