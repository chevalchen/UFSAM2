"""CPU-only checks for EXP-013 diagnostic definitions."""
import unittest
import numpy as np
from run_exp013 import audit, summarize


class TestAudit(unittest.TestCase):
    def setUp(self):
        self.a, self.b, self.bg = np.eye(3, dtype=bool)[:, None, :]
        self.parent = self.a | self.b
        self.full = self.parent | self.bg

    def test_selection_and_errors(self):
        a, b = self.a, self.b
        row = audit([np.stack([self.full, a, b]), np.stack([self.full, b, a])],
                    [0, 0], [a, b], self.parent)
        summary = summarize([dict(pair=[1, 2, 4, 5], **row)])
        self.assertEqual(summary['recoverable'], 1)
        self.assertEqual(summary['identical_failed'], 1)
        self.assertEqual(summary['error_pixels'], dict(in_parent=2, outside=2, missed=0))
        self.assertEqual(summary['merged']['mean'], 1)
        self.assertEqual(summary['directed_recall']['mean'], 0)

    def test_no_cross_prompt_oracle(self):
        a, b = self.a, self.b
        row = audit([np.stack([a, a, b]), np.stack([a, a, a])], [0, 0], [a, b], self.parent)
        self.assertFalse(row['attainable'])
        self.assertEqual(row['prompts'][0]['directed_recall'], 1)
        self.assertEqual(row['prompts'][1]['directed_recall'], 0)

    def test_inclusive_threshold_and_absent_edges(self):
        masks = np.stack([self.parent] * 3)
        row = audit([masks, masks], [0, 0], [self.parent, self.a], self.parent)
        self.assertTrue(row['success'])
        self.assertIsNone(row['prompts'][0]['merged'])
        self.assertEqual(summarize([dict(pair=[1, 2, -1, 4], **row)])['failed_parts'], 0)


if __name__ == '__main__':
    unittest.main()
