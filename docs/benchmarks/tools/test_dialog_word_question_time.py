import unittest

import dialog_word_question_time as q


class QuestionTimeTest(unittest.TestCase):
    def test_positions_cover_short_and_long_prompts(self):
        seq, opts, code, ids = q.prepare(16530, "both")
        q.validate(seq, code)
        self.assertEqual(opts[-4:], ["--input-pauses", "choose", "0,0,0,3,4,5,-3,-2,-1", "1909"])
        for arm in ("last", "all"):
            seq2, opts2, code2, ids2 = q.prepare(16530, arm)
            self.assertEqual(
                (seq, opts[:-4], code.vocab, ids), (seq2, opts2[:-4], code2.vocab, ids2)
            )
        self.assertEqual(q.ARMS["all"][1], 1)
        self.assertEqual(q.ARMS["both"][0], q.ARMS["all"][0])
        for pos in q.SITES.values():
            self.assertEqual(3 * pos.count(0), len(pos))
            self.assertEqual(q.m.HALF % len(pos), 0)
