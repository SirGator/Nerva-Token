import unittest

from token_halting_policy import choose_ids


class TokenHaltingPolicyTests(unittest.TestCase):
    def test_requires_frequent_complete_and_favorable_followups(self):
        def row(token, future, horizon=8):
            return {"input_token": token, "followup_tokens": horizon,
                    "shallow_loss": 1.0, "full_loss": 1.2, "followup_loss_delta": future}

        self.assertEqual(choose_ids(
            [row(1, 0.1)] * 8 + [row(2, 0.3)] * 8
            + [row(3, 0.1)] * 7 + [row(3, 0.1, 7)]
        ), [1])


if __name__ == "__main__":
    unittest.main()
