import unittest
import numpy as np
import pandas as pd
from analysis_tools import example_data, summary, relationship, compare_groups

class AnalysisTests(unittest.TestCase):
    def test_example_reproducible(self):
        pd.testing.assert_frame_equal(example_data(), example_data())
        self.assertEqual(len(example_data()), 180)

    def test_summary_nonfinite(self):
        df = pd.DataFrame({"n": [1, 2, np.nan, np.inf]})
        out = summary(df, ["n"])
        self.assertEqual(out.loc["n", "count"], 2)
        self.assertEqual(out.loc["n", "missing / nonfinite"], 2)
        self.assertAlmostEqual(out.loc["n", "mean"], 1.5)

    def test_relationship(self):
        df = pd.DataFrame({"a": [1, 2, 3, 4], "b": [2, 4, 6, 8]})
        for method in ["Pearson", "Spearman"]:
            _, out = relationship(df, "a", "b", method)
            self.assertAlmostEqual(out["Correlation"], 1)
            self.assertAlmostEqual(out["Slope"], 2)

    def test_constant_relationship(self):
        with self.assertRaises(ValueError):
            relationship(pd.DataFrame({"a": [1, 1, 1], "b": [2, 3, 4]}), "a", "b")

    def test_groups(self):
        df = pd.DataFrame({"group": ["A"]*3 + ["B"]*3, "score": [1,2,3,4,5,6]})
        table, result = compare_groups(df, "score", "group", "A", "B")
        self.assertEqual(list(table["N"]), [3,3])
        self.assertAlmostEqual(result["Mean difference (first − second)"], -3)
        self.assertLess(result["95% CI lower"], -3)
        self.assertGreater(result["95% CI upper"], -3)

if __name__ == "__main__":
    unittest.main()
