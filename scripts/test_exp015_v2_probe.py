import unittest
import numpy as np

from exp015_v2_probe import correspondence, evaluate, hierarchy, predict


class TestProbe(unittest.TestCase):
    def setUp(self):
        self.whole = np.ones((12,12), bool)
        self.part = self.whole.copy()
        self.part[:,6:] = False
        self.m = np.stack([self.part, self.whole])
        self.features = np.stack([np.eye(4), np.eye(4)])

    def test_switch(self):
        mp = correspondence(self.features)
        for gt in (self.whole, self.part):
            support = gt[::6,::6]
            out, _, _, _, _ = predict(self.m,[1],support,mp)
            np.testing.assert_array_equal(out,gt)

    def test_dedup_and_empty(self):
        out, _, _, _, action = predict(np.empty((0,12,12),bool), np.array([],int),
                                       self.part[::6,::6], correspondence(self.features))
        self.assertFalse(out.any())
        self.assertEqual(action,-1)
        u,e = hierarchy(self.m,[])
        self.assertFalse(u.any() or e)
        _,e = hierarchy(self.m[[0,0,1]],[2])
        self.assertEqual(len(e),1)
        self.assertEqual(e[0][:2], (0,-1))

    def test_local_parent_preserves_other_region(self):
        parent = self.whole.copy()
        parent[:,9:] = False
        u, edges = hierarchy(np.stack([self.whole, parent, self.part]),[0])
        child, pid, extra = next(e for e in edges if e[0]==2)
        self.assertEqual(pid,1)
        np.testing.assert_array_equal(u & ~extra, self.part | ~parent)

    def test_cache_labels_never_choose_action(self):
        data = dict(features=self.features)
        for j in "01":
            data.update({j+"masks":np.packbits(self.m,axis=0), j+"xy":np.zeros((2,2)),
                         j+"used":np.array([1]), j+"support":self.part[::6,::6],
                         j+"gt":self.whole if j=="0" else self.part,
                         j+"iou":1 if j=="0" else .5})
        a,b = evaluate(data)
        self.assertEqual(a["action"],b["action"])
        self.assertEqual((a["final"],b["final"]),(.5,1.))


if __name__ == "__main__":
    unittest.main()
