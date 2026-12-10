from typing import Any

from torch.utils.data import Dataset


class ClassificationDataset(Dataset):
    """Base of the MCQA datasets: the loaded data, its answer labels and the prompt preamble.

    Answer labels are the letters A, B, ... (``n_labels`` of them).
    """

    def __init__(self, dataset: Dataset, n_labels: int, preamble: str):
        self.dataset = dataset
        self.n_labels = n_labels
        self.preamble = preamble

    @property
    def label_chars(self) -> list:
        return [chr(ord('A') + i) for i in range(self.n_labels)]

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> Any:
        raise NotImplementedError
