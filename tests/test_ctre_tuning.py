import unittest
import numpy as np
from tune_ctre import Budget, _candidate_cfg, expand_params, make_tuning_indices, selection_id, token_head_choices

class CTRETuningTests(unittest.TestCase):

    def test_token_head_pairs_are_valid(self):
        expected = {'isolet': {2, 4, 6, 8, 16}, 'california_housing': {2, 4, 8}}
        for dataset, expected_dims in expected.items():
            observed_dims = set()
            for label in token_head_choices(dataset):
                out = expand_params({'token_head': label})
                observed_dims.add(out['token_dim'])
                self.assertEqual(out['token_dim'] % out['n_heads'], 0)
            self.assertEqual(observed_dims, expected_dims)

    def test_selection_id_includes_fidelity_budget(self):
        params = {'token_dim': 6, 'n_heads': 2}
        low = Budget('screen', 3, 15, 15)
        full = Budget('full', 8, 60, 60)
        self.assertNotEqual(selection_id(params, low), selection_id(params, full))

    def test_tuning_partitions_do_not_touch_outer_test(self):
        y = np.tile(np.arange(3), 40)
        tr = np.arange(90)
        weight_val = np.arange(90, 105)
        outer_test = np.arange(105, 120)
        core, weight, tune, outer = make_tuning_indices(y, (tr, weight_val, outer_test), 'classification', 0.2)
        parts = [set(core), set(weight), set(tune), set(outer)]
        for i in range(len(parts)):
            for j in range(i + 1, len(parts)):
                self.assertFalse(parts[i].intersection(parts[j]))
        self.assertEqual(set(outer), set(outer_test))

    def test_stage_budget_overrides_member_count_and_epochs(self):
        budget = Budget('screen', 3, 15, 16)
        candidate = {'token_dim': 4, 'n_heads': 1, 'n_layers': 1, 'group_size': 2, 'lr_pretrain': 0.001, 'lr_base': 0.001, 'base_learner_hidden': 64}
        cfg, params = _candidate_cfg({}, {}, {}, candidate, budget, 8, 3, 'classification')
        self.assertEqual(cfg.n_members, 3)
        self.assertTrue(cfg.use_group_reencoding)
        self.assertEqual(params['pretrain_epochs'], 15)
        self.assertEqual(params['ensemble_base_epochs'], 16)
if __name__ == '__main__':
    unittest.main(verbosity=2)
