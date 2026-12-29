"""Matched cell optimization after formation of the local contacts."""
import unittest
import direct_local_cell as cell


def record(setting):
    r = dict(bias_rule=setting[1],memory_rule=setting[2],moments=0,moment_bytes=0,updates=80)
    for name in cell.GROUPS:
        r.update({name+"_bias_rms":0., name+"_memory_mean":.3000000119, name+"_memory_rms":0.})
    return r


class CellStudy(unittest.TestCase):
    def test_cells_match_on_handoff_and_allocate_only_live_optimizer_moments(self):
        for setting in cell.GRID:
            r = record(setting)
            n = cell.arrays(setting) * 526
            final = dict(r, updates=1024, moments=n, moment_bytes=n*24)
            cell.audit_cells(setting,[r,final])
            for bad in [dict(r, core_memory_mean=.25), dict(r, moments=1, moment_bytes=24),
                        dict(final, input_memory_mean=.55),dict(final, output_bias_rms=float("nan")),
                        dict(final, memory_rule="unknown"), dict(final, moment_bytes=n*24+1)]:
                with self.assertRaises(ValueError):
                    cell.audit_cells(setting,[bad])
            with self.assertRaises(ValueError):
                cell.audit_cells(setting,[r,final,dict(final,input_bias_rms=.1)])

    def test_only_local_memory_can_differ_between_groups(self):
        for s in cell.GRID[:2]:
            n = cell.arrays(s)*526
            r = dict(record(s), updates=256,moments=n,moment_bytes=24*n,output_memory_rms=.2)
            if s[2] == "shared":
                with self.assertRaises(ValueError):
                    cell.audit_cells(s,[r])
            else:
                cell.audit_cells(s,[r])

    def test_effects_and_predeclared_selection(self):
        arms = cell.GRID[:4]
        values = {a:{(1,1):v} for a,v in zip(arms,(9.,7.,6.,2.))}
        self.assertEqual(cell.effects({a:v[1,1] for a,v in values.items()},2.),(4.,3.,7.,2.))
        hits = dict.fromkeys(arms,3)
        self.assertEqual(cell.choose(values,hits), arms[-1])
        values = dict.fromkeys(arms, {(1,1):3.})
        self.assertEqual(cell.choose(values,hits),arms[0])
        hits[arms[2]] = hits[arms[3]] = 5
        self.assertEqual(cell.choose(values,hits),arms[2])

    def test_unique_gain_controls_and_no_seed_overlap(self):
        for s in cell.GRID[1:]:
            settings,seeds,split,books = cell.plan(s)
            self.assertEqual(set(settings),{cell.REFERENCE,s,(s[0],"sgd","shared")})
            self.assertEqual(len(settings),len(set(settings)))
            self.assertFalse(set(seeds) & set(cell.plan(None)[1]))
            self.assertEqual(split,"test")
            self.assertEqual(books,cell.base.TEST)
        with self.assertRaises(ValueError):
            cell.plan(cell.REFERENCE)
