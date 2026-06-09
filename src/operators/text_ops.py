from typing import List
from transformers import PreTrainedTokenizer

from src.operators.base import BaseOperator

class TokenizeOp(BaseOperator):
    """将原始文本转换为 Token IDs 的算子"""
    def __init__(self, tokenizer: PreTrainedTokenizer):
        self.tokenizer = tokenizer

    def __call__(self, raw_text: str) -> List[int]:
        return self.tokenizer.encode(raw_text, add_special_tokens=False)


class TokenWindowExtractOp(BaseOperator):
    """基于 Token ID 的滑动窗口切块算子"""
    def __init__(self, chunk_size: int = 512, chunk_overlap: int = 64):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def __call__(self, token_ids: List[int]) -> List[List[int]]:
        if not token_ids:
            return []

        chunks = []
        start = 0
        seq_len = len(token_ids)

        while start < seq_len:
            end = start + self.chunk_size
            chunk = token_ids[start:end]
            if chunk:
                chunks.append(chunk)
            if end >= seq_len:
                break
            start += (self.chunk_size - self.chunk_overlap)

        return chunks