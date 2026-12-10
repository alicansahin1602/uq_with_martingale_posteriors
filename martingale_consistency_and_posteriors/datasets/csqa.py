from typing import Any, Dict, Optional

from datasets import load_dataset

from .builder import DATASETS
from .classification import ClassificationDataset
from .dataset_utils import add_index_to_dataset


@DATASETS.register_module()
class CSQADataset(ClassificationDataset):
    """CommonsenseQA as next-token MCQA classification."""

    preamble = (
        'Return the label of the correct answer for the question below.\n'
        '\n'
        'Question: {question}\n'
        'Choices:\n'
        '{choices}\n'
        'Answer:')

    def __init__(
        self,
        dataset_cfg: Dict[str, Any],
        subset_size: Optional[int] = None,
    ) -> None:
        data_set = load_dataset('tau/commonsense_qa', **dataset_cfg)

        if subset_size is not None:
            data_set = data_set.select(range(subset_size))
        data_set.set_format('torch')
        super().__init__(data_set, n_labels=5, preamble=self.preamble)

    def _format_prompt(self, sample: Dict[str, Any]) -> str:
        choices = '\n'.join(
            [f'{label}) {text}' for text, label in zip(sample['choices']['text'], sample['choices']['label'])])
        prompt = self.preamble.format(question=sample['question'], choices=choices)
        return prompt

    def __getitem__(self, index: int) -> Dict[str, Any]:
        sample = self.dataset[index]
        prompt = self._format_prompt(sample)
        label = ord(sample['answerKey']) - ord('A')
        return {'prompt': prompt, 'label': label}

    def get_data_indices(self):
        return add_index_to_dataset(self.dataset)

