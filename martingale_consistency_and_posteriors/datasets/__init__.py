# MCQA prompt format and the next-token answer-classification setup are inherited
# from the IB-EDL reference implementation (https://github.com/sandylaker/ib-edl).

from .arc import ARCDataset
from .builder import DATASETS
from .classification import ClassificationDataset
from .csqa import CSQADataset
from .gpqa import GPQADataset
from .local_mcqa import LocalMCQADataset

__all__ = [
    'DATASETS',
    'ClassificationDataset',
    'ARCDataset',
    'CSQADataset',
    'GPQADataset',
    'LocalMCQADataset',
]
