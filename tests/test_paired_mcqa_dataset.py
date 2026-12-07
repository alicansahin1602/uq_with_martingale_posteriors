"""Check paired ambiguity controls, missing gold labels, and unchanged inference."""

import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
from mmengine import Config

from martingale_consistency_and_posteriors.datasets import DATASETS, LocalMCQADataset
from martingale_consistency_and_posteriors.utils.martingale_helpers import (
    compute_martingale_metrics, compute_martingale_sampling_metrics,
    run_martingale_sampling_check,
)
from martingale_consistency_and_posteriors.utils.prompt_strategies import build_prompt_strategy
from tools.preview_prompt_strategies import preview_configs
from tools import martingale_property as runner


ROOT = Path(__file__).resolve().parents[1]
N_PAIRS = 24   # selected from the 50-question pools: useful for both models in the step-0 screen
N_POOL = 50
RESOLVED_KEYS = [row['answer_key'] for row in json.loads((ROOT / 'data/datasets/resolved_mcqa.json').read_text())]


def build(condition, **kwargs):
    """Use the same local adapter as simple_mcqa, without HF downloads."""
    return LocalMCQADataset(
        f'data/datasets/{condition}_mcqa.json',
        allow_unlabeled=condition == 'ambiguous', **kwargs,
    )


def mock_probs(prompts):
    probabilities = np.tile([0.1, 0.6, 0.2, 0.1], (len(prompts), 1))
    return np.log(probabilities), probabilities


class PairedMCQATests(unittest.TestCase):
    def test_matched_pairs_differ_by_one_resolving_sentence(self):
        ambiguous, resolved = [json.loads((ROOT / f'data/datasets/{name}_mcqa.json').read_text())
                               for name in ('ambiguous', 'resolved')]
        self.assertEqual(len(ambiguous), N_PAIRS)
        self.assertEqual(len(resolved), N_PAIRS)
        self.assertEqual(len({item['pair_id'] for item in ambiguous}), N_PAIRS)
        for a, r in zip(ambiguous, resolved):
            with self.subTest(pair=a['pair_id']):
                self.assertEqual(a['pair_id'], r['pair_id'])
                self.assertEqual(a['choices'], r['choices'])
                self.assertEqual(len(set(a['choices'])), 4)
                self.assertEqual(r['question'].replace(r['resolving_information'] + ' ', ''), a['question'])
                self.assertIsNone(a['answer_key'])
                self.assertGreaterEqual(len(a['plausible_answer_keys']), 2)
                self.assertTrue(set(a['plausible_answer_keys']).issubset('ABCD'))
                self.assertIn(r['answer_key'], a['plausible_answer_keys'])
                self.assertEqual(r['plausible_answer_keys'], [r['answer_key']])

    def test_selected_rows_are_unchanged_rows_of_the_pools(self):
        for name in ('ambiguous', 'resolved'):
            with self.subTest(dataset=name):
                rows = json.loads((ROOT / f'data/datasets/{name}_mcqa.json').read_text())
                pool = json.loads((ROOT / f'data/datasets/{name}_mcqa_pool.json').read_text())
                self.assertEqual(len(pool), N_POOL)
                by_id = {row['pair_id']: row for row in pool}
                for row in rows:
                    self.assertEqual(row, by_id[row['pair_id']])
                order = [list(by_id).index(row['pair_id']) for row in rows]
                self.assertEqual(order, sorted(order))   # pool order is kept
        pools = [json.loads((ROOT / f'data/datasets/{n}_mcqa_pool.json').read_text()) for n in ('ambiguous', 'resolved')]
        for a, r in zip(*pools):
            self.assertEqual(a['pair_id'], r['pair_id'])
            self.assertEqual(r['question'].replace(r['resolving_information'] + ' ', ''), a['question'])

    def test_labels_metadata_isolation_and_explicit_opt_in(self):
        ambiguous = build('ambiguous')
        resolved = build('resolved')
        self.assertEqual(ambiguous.get_true_labels(), [-1] * N_PAIRS)
        self.assertEqual(resolved.get_true_labels(), ['ABCD'.index(k) for k in RESOLVED_KEYS])
        self.assertEqual(list(ambiguous.get_data_indices()), list(resolved.get_data_indices()))
        self.assertEqual([build('ambiguous', noisy_level=1)[i]['label'] for i in range(N_PAIRS)], [-1] * N_PAIRS)
        for dataset in (ambiguous, resolved):
            for item in dataset:
                self.assertTrue(item['prompt'].endswith('\nAnswer:'))
                for private_field in ('pair_id', 'answer_key', 'design_note', 'plausible_answer_keys'):
                    self.assertNotIn(private_field, item['prompt'])
        with self.assertRaises(ValueError):
            LocalMCQADataset('data/datasets/ambiguous_mcqa.json')
        missing = [{'question': 'Q?', 'choices': ['one', 'two', 'three', 'four']}]
        with patch('martingale_consistency_and_posteriors.datasets.local_mcqa.json.load', return_value=missing):
            with self.assertRaisesRegex(ValueError, 'answer_key is required'):
                build('ambiguous')

    def test_all_six_model_configs_build(self):
        for condition in ('ambiguous', 'resolved'):
            for model in ('gpt4o_mini', 'deepseek_v4_pro', 'qwen2_7b'):
                name = f'{condition}_mcqa_{model}'
                config = Config.fromfile(str(ROOT / f'configs/{name}/{name}.yaml'))
                dataset = DATASETS.build(config.data.test, default_args={'tokenizer': None})
                self.assertEqual(len(dataset), N_PAIRS)
                self.assertEqual(dataset.label_chars, list('ABCD'))

    def test_both_datasets_with_every_prompt_configuration(self):
        for name, config in preview_configs().items():
            pair_indices = []
            for condition in ('ambiguous', 'resolved'):
                with self.subTest(prompt=name, condition=condition):
                    result = run_martingale_sampling_check(
                        mock_probs, 4, build(condition), np.random.default_rng(60),
                        K=3, J=1, seed=60, n_samples=5,
                        prompt_strategy=build_prompt_strategy(config),
                    )
                    pair_indices.append(result['data_indices'])
                    self.assertEqual(result['probs'].shape, (5, 1, 3, 4))
                    np.testing.assert_allclose(result['residuals'], 0, atol=1e-15)
                    metrics = compute_martingale_sampling_metrics(result)
                    if condition == 'ambiguous':
                        self.assertTrue(np.isnan(metrics['accuracy_at_p0']))
                    else:
                        # mock_probs always favours B; the runner draws n_samples questions at random.
                        expected = np.mean([RESOLVED_KEYS[i] == 'B' for i in result['data_indices']])
                        self.assertAlmostEqual(metrics['accuracy_at_p0'], expected)
            np.testing.assert_array_equal(*pair_indices)

    def test_accuracy_excludes_missing_labels_without_discarding_trajectories(self):
        probabilities = np.tile([0.1, 0.6, 0.2, 0.1], (3, 3, 1))
        mixed = compute_martingale_metrics(probabilities, np.array([-1, 1, 2]))
        self.assertEqual(mixed['accuracy_at_p0'], 0.5)
        self.assertEqual(mixed['tv_per_question'].shape, (3,))
        unlabeled = compute_martingale_metrics(probabilities, np.array([-1, -1, -1]))
        self.assertTrue(np.isnan(unlabeled['accuracy_at_p0']))
        labeled = compute_martingale_metrics(probabilities, np.array([1, 1, 2]))
        self.assertEqual(labeled['accuracy_at_p0'], 2 / 3)

    def test_cli_reports_na_and_saves_unlabeled_results(self):
        config = ROOT / 'configs/ambiguous_mcqa_gpt4o_mini/ambiguous_mcqa_gpt4o_mini.yaml'
        with tempfile.TemporaryDirectory() as directory:
            args = ['runner', '--config', str(config), '--work-dir', directory,
                    '--mode', 'sampling', '--n-samples', '5', '--K', '3', '--seed', '60',
                    '--prompt-config', str(ROOT / 'configs/prompts/counts_mean_probs.yaml')]
            output = io.StringIO()
            with patch('sys.argv', args), patch('sys.stdout', output), \
                    patch.object(runner, 'setup_logger', return_value=MagicMock()), \
                    patch.object(runner, '_build_openai_martingale_sampling_provider', return_value=mock_probs):
                runner.main()
            self.assertIn('N/A (no unique ground-truth answers)', output.getvalue())
            paths = list(Path(directory).rglob('martingale_sampling_results.npz'))
            self.assertEqual(len(paths), 1)
            with np.load(paths[0], allow_pickle=True) as result:
                np.testing.assert_array_equal(result['true_labels'], [-1] * 5)
                self.assertEqual(result['probs'].shape, (5, 1, 3, 4))


if __name__ == '__main__':
    unittest.main()
