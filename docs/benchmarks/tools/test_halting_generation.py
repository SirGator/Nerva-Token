from itertools import product
import unittest

from halting_generation import TEST, verify


class HaltingGenerationTests(unittest.TestCase):
    def test_requires_full_depth_identity_and_complete_prompt_grid(self):
        rows = [dict(document=book, offset=offset, prompt_tokens=48, generated_tokens=64,
                     full_steps=224, policy_steps=224, shared_head=64, full_text="same",
                     policy_text="same")
                for book, offset in product(TEST, range(0, 1024, 128))]
        verify(rows, active=False)
        with self.assertRaisesRegex(ValueError, "missing 1 prompts"):
            verify(rows[:-1], active=False)
        rows[0]["policy_text"] = "different"
        with self.assertRaisesRegex(ValueError, "replay diverged"):
            verify(rows, active=False)
        rows[0].update(policy_steps=223, shared_head=12)
        verify(rows, active=True)


if __name__ == "__main__":
    main()
