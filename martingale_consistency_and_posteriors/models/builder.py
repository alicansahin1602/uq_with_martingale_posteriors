from copy import deepcopy
from typing import Any, Dict, Tuple

import torch
import transformers
from transformers import PreTrainedModel, PreTrainedTokenizer

from ..utils import Device, setup_logger


def get_model_and_tokenizer(
        model_name_or_path: str,
        model_cfg: Dict[str, Any],
        tokenizer_cfg: Dict[str, Any],
        special_tokens: Dict[str, str],
        device: Device = 'cuda:0') -> Tuple[PreTrainedModel, PreTrainedTokenizer]:
    """Load a local Hugging Face causal LM and its tokenizer (api_model.provider: huggingface)."""
    logger = setup_logger('ib-edl')
    model_cfg = deepcopy(model_cfg)
    tokenizer_cfg = deepcopy(tokenizer_cfg)

    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    logger.info('Set torch.backends.cuda.enable_flash_sdp and torch.backends.cuda.enable_mem_efficient_sdp to False.')

    model_cls_name = model_cfg.pop('type')
    model_cls = getattr(transformers, model_cls_name)

    model_torch_dtype = model_cfg.get('torch_dtype', None)
    if model_torch_dtype is not None and model_torch_dtype != 'auto':
        model_cfg.update({'torch_dtype': getattr(torch, model_cfg['torch_dtype'])})
    model = model_cls.from_pretrained(model_name_or_path, **model_cfg)
    model.to(device)

    tokenizer_cls = getattr(transformers, tokenizer_cfg.pop('type'))
    tokenizer = tokenizer_cls.from_pretrained(model_name_or_path, **tokenizer_cfg)
    tokenizer_special_tokens = {
        k: getattr(tokenizer, v.split('.')[-1]) if isinstance(v, str) and v.startswith('tokenizer') else v
        for k,
        v in special_tokens.items()
    }
    if len(tokenizer_special_tokens) > 0:
        tokenizer.add_special_tokens(tokenizer_special_tokens)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    return model, tokenizer
