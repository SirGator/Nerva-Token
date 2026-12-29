import unittest

import dialog_word_input_ablation as a
import dialog_word_receptors as rec


class ReceptorTest(unittest.TestCase):
    def test_equal_budgets_and_same_assignment(self):
        for plan in rec.PLANS:
            source = (rec.tail if plan == "finish" else rec.k).prepare(16531, plan)
            for k in rec.CHOICES:
                batches, opts, code, ids = rec.prepare(16531, f"{plan}-{k}")
                self.assertEqual(opts, source[1] + ["--shared-input", k])
                self.assertEqual(batches, source[0])
                self.assertEqual(code.vocab, source[2].vocab)
                self.assertEqual(ids, source[3])
        with self.assertRaises(ValueError):
            rec.prepare(16531, "wrong")

    def test_acute_intervention_identities_are_verified(self):
        _, opts, code, _ = rec.k.prepare(16532, "short")
        run = {"seed": 16532, "settings": opts, "vocab": code.vocab}
        _, _, wait, _, pairs, ports = a.pulse.pulses(run)
        self.assertEqual(len(pairs), 96)
        self.assertEqual({code.vocab[i] for i in ports}, set(rec.m.z.SYLLABLES))
        case = next(a.check.targets(rec.m.words(16532)[1]))[0]
        qs = [case]
        obs = {
            "engine_sha256": "a",
            "questions": a.p.t.fingerprint(qs),
            "options": [
                "raw",
                "--probe-input",
                "bias",
                ",".join(map(str, ports)),
                "--response-wait",
                str(wait),
            ],
            "ids": [code.encode(case.answer)],
        }

        def verify(opt):
            return a.p.t.decode(obs, code, qs, "a", wait, probe_input=opt)

        self.assertEqual(verify(("bias", ports)), {case.prompt: case.answer})
        for opt in [None, ("memory", ports), ("bias", ports[:-1])]:
            with self.assertRaises(ValueError):
                verify(opt)
