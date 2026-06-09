import torch
from typing import Dict

from src.embedders.base import BaseEmbedder
from src.utils.types import Modality

class VisionEmbedder(BaseEmbedder):
    """基于 timm 的视觉特征嵌入器"""
    def __init__(self, model_name: str, device: str = "cpu"):
        super().__init__(
            model_name,
            Modality.VISION,
            device
        )

    def _load_model(self, model_name):
        import timm
        return timm.create_model(
            model_name, pretrained=True, num_classes=0)

    def embed(self, batch: torch.Tensor) -> torch.Tensor:
        if not isinstance(batch, torch.Tensor):
            raise TypeError("VisionEmbedder expects a torch.Tensor batch.")

        batch = batch.to(self.device)
        with torch.no_grad():
            features = self.model(batch)
            return features.cpu()


class TextEmbedder(BaseEmbedder):
    """基于 transformers 的文本特征嵌入器"""
    def __init__(self, model_name: str, device: str = "cpu"):
        super().__init__(
            model_name,
            Modality.TEXT,
            device
        )

    def _load_model(self, model_name):
        from transformers import AutoModel
        return AutoModel.from_pretrained(model_name)

    def embed(self, batch_inputs: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        接收已经 Tokenize 并 Collate 好的 Tensor 字典
        期望包含: 'input_ids', 'attention_mask'
        """
        inputs = {k: v.to(self.device) for k, v in batch_inputs.items()}

        with torch.no_grad():
            outputs = self.model(**inputs)
            attention_mask = inputs['attention_mask']
            token_embeddings = outputs.last_hidden_state

            input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
            sum_embeddings = torch.sum(token_embeddings * input_mask_expanded, 1)
            sum_mask = torch.clamp(input_mask_expanded.sum(1), min=1e-9)

            features = sum_embeddings / sum_mask
            return features.cpu()
