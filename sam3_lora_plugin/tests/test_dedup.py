import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from isat_sam3_lora_plugin.dedup import filter_duplicates


def mask(x1, y1, x2, y2):
    a = np.zeros((100, 100), dtype=np.uint8)
    a[y1:y2, x1:x2] = 1
    return a


class DedupTests(unittest.TestCase):
    def test_same_category_keeps_best_and_neighbour(self):
        a, b = mask(10, 10, 20, 20), mask(22, 10, 32, 20)
        out, s = filter_duplicates([('fastner', .6, a), ('fastner', .9, a), ('fastner', .7, b)], [])
        self.assertEqual([v[1] for v in out], [.9, .7])
        self.assertEqual(s['new'], 1)

    def test_existing_annotation_wins_and_confusable_groups(self):
        a = mask(10, 10, 20, 20)
        records = [('fastner', .95, a), ('fastener_2', .9, a)]
        out, s = filter_duplicates(records, [('fastner_1', 1.0, a)])
        self.assertEqual(len(out), 0)
        self.assertEqual(s['existing'], 2)
        out, s = filter_duplicates(records, [('fastner_1', 1.0, a)], cross_class=False)
        self.assertEqual(len(out), 2)

    def test_parent_child_not_removed(self):
        a, b = mask(10, 10, 90, 90), mask(12, 12, 18, 18)
        out, _ = filter_duplicates([('Battery Pack', .99, a), ('fastner', .8, b)], [])
        self.assertEqual(len(out), 2)

    def test_cross_class_high_iou_only_and_toggle(self):
        a, b = mask(10, 10, 20, 20), mask(11, 10, 21, 20)
        records = [('copperbar', .9, a), ('copperbar_1', .8, b)]
        self.assertEqual(len(filter_duplicates(records, [], threshold=.8)[0]), 1)
        self.assertEqual(len(filter_duplicates(records, [], threshold=.9)[0]), 2)
        self.assertEqual(len(filter_duplicates(records, [], threshold=.8, cross_class=False)[0]), 2)

    def test_empty_and_invalid_shape(self):
        out, s = filter_duplicates([('fastner', .7, np.zeros((10,10)))], [])
        self.assertFalse(out)
        self.assertEqual(s['empty'], 1)
        with self.assertRaises(ValueError):
            filter_duplicates([('fastner', .7, np.ones((10,10)))], [('fastner', 1, np.ones((9,9)))])


if __name__ == '__main__':
    unittest.main()
