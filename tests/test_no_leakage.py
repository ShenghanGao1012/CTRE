import tempfile
import unittest
from pathlib import Path
import pandas as pd
import numpy as np
from run_baselines import _clf_splits, _assert_split_integrity, fold_pp, fold_pp_mixed, reg_metrics, save_or_validate_splits
from run_ctre_all import build_cfg, _make_ablation_cfg

class LeakageProtectionTests(unittest.TestCase):

    def test_test_values_do_not_change_training_transform(self):
        tr = np.array([0, 1, 2, 3])
        val = np.array([4])
        te = np.array([5])
        y = np.array([0, 1, 0, 1, 0, 1])
        a = pd.DataFrame({'num': [1, 2, 3, 4, 5, 6], 'cat': ['a', 'b', 'a', 'b', 'a', 'unseen']})
        b = a.copy()
        b.loc[5, 'num'] = 1000000000000.0
        b.loc[5, 'cat'] = 'another_unseen'
        out_a = fold_pp(a, y, tr, val, te, {}, 'classification')
        out_b = fold_pp(b, y, tr, val, te, {}, 'classification')
        np.testing.assert_allclose(out_a[0], out_b[0])
        np.testing.assert_allclose(out_a[2], out_b[2])
        self.assertAlmostEqual(float(out_a[4][0, 1]), float(out_b[4][0, 1]))

    def test_target_scaler_is_train_only_and_original_metrics_are_restored(self):
        X = np.arange(16, dtype=float).reshape(8, 2)
        y = np.array([10, 12, 14, 16, 1000, 1100, 2000, 3000], dtype=float)
        tr, val, te = (np.array([0, 1, 2, 3]), np.array([4, 5]), np.array([6, 7]))
        *_, yte, stats = fold_pp(X, y, tr, val, te, {}, 'regression', return_target_stats=True)
        self.assertAlmostEqual(stats['mean'], 13.0)
        pred = yte + 1.0
        metrics = reg_metrics(yte, pred, stats)
        self.assertAlmostEqual(metrics['normalized_rmse'], 1.0)
        self.assertAlmostEqual(metrics['rmse'], stats['std'])

    def test_mixed_tokenizer_vocabularies_are_train_only(self):
        tr = np.array([0, 1, 2, 3])
        val = np.array([4])
        te = np.array([5])
        y = np.arange(6, dtype=float)
        a = pd.DataFrame({'num': [1.0, 2.0, np.nan, 4.0, 5.0, 6.0], 'cat': ['a', 'b', 'a', None, 'a', 'unseen_a']})
        b = a.copy()
        b.loc[5, 'num'] = 1000000000000.0
        b.loc[5, 'cat'] = 'unseen_b'
        out_a = fold_pp_mixed(a, y, tr, val, te, {}, 'regression')
        out_b = fold_pp_mixed(b, y, tr, val, te, {}, 'regression')
        np.testing.assert_allclose(out_a[0], out_b[0])
        np.testing.assert_array_equal(out_a[1], out_b[1])
        np.testing.assert_allclose(out_a[3], out_b[3])
        np.testing.assert_array_equal(out_a[4], out_b[4])
        np.testing.assert_array_equal(out_a[7], out_b[7])
        self.assertEqual(out_a[10], out_b[10])
        self.assertEqual(int(out_a[7][0, 0]), out_a[10][0] - 1)

    def test_overlap_is_rejected(self):
        with self.assertRaises(ValueError):
            _assert_split_integrity([0, 1], [1, 2], [3], 4)

    def test_official_split_is_preserved(self):
        y = np.tile([0, 1], 10)
        cfg = {'method': 'official', 'official_train_size': 12, 'official_test_size': 8, 'validation_fraction_from_train': 0.25}
        splits = _clf_splits(y, cfg, [42, 52])
        for tr, val, te in splits:
            self.assertTrue(np.all(tr < 12))
            self.assertTrue(np.all(val < 12))
            np.testing.assert_array_equal(te, np.arange(12, 20))

    def test_split_file_mismatch_is_rejected(self):
        y = np.tile([0, 1], 20)
        splits = _clf_splits(y, {}, [42, 52])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'splits.npz'
            save_or_validate_splits(splits, path, len(y))
            save_or_validate_splits(splits, path, len(y))
            bad = list(splits)
            bad[0] = (bad[0][0], bad[0][1], bad[1][2])
            with self.assertRaises(ValueError):
                save_or_validate_splits(bad, path, len(y))

    def test_group_reencoding_yaml_value_is_propagated(self):
        cfg = build_cfg({}, {'use_group_reencoding': True}, 4, [], 3, 'classification')
        self.assertTrue(cfg.use_group_reencoding)
        off = _make_ablation_cfg(cfg, 'no_group_reencoding', 4, [])
        full = _make_ablation_cfg(cfg, 'full_ctre', 4, [])
        self.assertFalse(off.use_group_reencoding)
        self.assertTrue(full.use_group_reencoding)
if __name__ == '__main__':
    unittest.main(verbosity=2)
