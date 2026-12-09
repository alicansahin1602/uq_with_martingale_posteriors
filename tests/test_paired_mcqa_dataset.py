"""Check the ambiguous MCQA set, missing gold labels, and unchanged inference."""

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
N_QUESTIONS = 24


def build(**kwargs):
    """The local JSON adapter, without HF downloads."""
    return LocalMCQADataset('data/datasets/ambiguous_mcqa.json', allow_unlabeled=True, **kwargs)


def mock_probs(prompts):
    probabilities = np.tile([0.1, 0.6, 0.2, 0.1], (len(prompts), 1))
    return np.log(probabilities), probabilities


class AmbiguousMCQATests(unittest.TestCase):
    def test_rows_have_no_gold_answer_and_several_plausible_ones(self):
        rows = json.loads((ROOT / 'data/datasets/ambiguous_mcqa.json').read_text())
        self.assertEqual(len(rows), N_QUESTIONS)
        self.assertEqual(len({row['pair_id'] for row in rows}), N_QUESTIONS)
        for row in rows:
            with self.subTest(pair=row['pair_id']):
                self.assertEqual(len(set(row['choices'])), 4)
                self.assertIsNone(row['answer_key'])
                self.assertGreaterEqual(len(row['plausible_answer_keys']), 2)
                self.assertTrue(set(row['plausible_answer_keys']).issubset('ABCD'))

    def test_labels_metadata_isolation_and_explicit_opt_in(self):
        ambiguous = build()
        self.assertEqual(ambiguous.get_true_labels(), [-1] * N_QUESTIONS)
        self.assertEqual(list(ambiguous.get_data_indices()), list(range(N_QUESTIONS)))
        self.assertEqual([build(noisy_level=1)[i]['label'] for i in range(N_QUESTIONS)], [-1] * N_QUESTIONS)
        for item in ambiguous:
            self.assertTrue(item['prompt'].endswith('\nAnswer:'))
            for private_field in ('pair_id', 'answer_key', 'design_note', 'plausible_answer_keys'):
                self.assertNotIn(private_field, item['prompt'])
        with self.assertRaises(ValueError):
            LocalMCQADataset('data/datasets/ambiguous_mcqa.json')
        missing = [{'question': 'Q?', 'choices': ['one', 'two', 'three', 'four']}]
        with patch('martingale_consistency_and_posteriors.datasets.local_mcqa.json.load', return_value=missing):
            with self.assertRaisesRegex(ValueError, 'answer_key is required'):
                build()

    def test_all_three_ambiguous_model_configs_build(self):
        for model in ('gpt4o_mini', 'deepseek_v4_pro', 'qwen2_7b'):
            name = f'ambiguous_mcqa_{model}'
            config = Config.fromfile(str(ROOT / f'configs/{name}/{name}.yaml'))
            dataset = DATASETS.build(config.data.test, default_args={'tokenizer': None})
            self.assertEqual(len(dataset), N_QUESTIONS)
            self.assertEqual(dataset.label_chars, list('ABCD'))

    def test_every_prompt_configuration(self):
        for name, config in preview_configs().items():
            with self.subTest(prompt=name):
                result = run_martingale_sampling_check(
                    mock_probs, 4, build(), np.random.default_rng(60),
                    K=3, J=1, seed=60, n_samples=5,
                    prompt_strategy=build_prompt_strategy(config),
                )
                self.assertEqual(result['probs'].shape, (5, 1, 3, 4))
                np.testing.assert_allclose(result['residuals'], 0, atol=1e-15)
                metrics = compute_martingale_sampling_metrics(result)
                self.assertTrue(np.isnan(metrics['accuracy_at_p0']))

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
