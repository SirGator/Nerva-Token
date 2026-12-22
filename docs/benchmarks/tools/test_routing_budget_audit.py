import unittest

from routing_budget_audit import BUDGETS, select


class RoutingBudgetAuditTests(unittest.TestCase):
    def test_selects_actual_edge_savings_and_checks_all_seeds(self):
        rows = {budget: (3.0, 100) for budget in BUDGETS}
        rows.update({"1": (3.02, 10), "2": (3.005, 20), "4": (3.001, 50)})
        self.assertEqual(select({"37": rows}), "2")
        self.assertEqual(select({"37": rows, "91": rows | {"2": (3.02, 20)}}), "4")
        self.assertEqual(select({"37": rows | {"2": (3.0, 100), "4": (3.0, 100)}}), "archive")


if __name__ == "__main__":
    unittest.main()
