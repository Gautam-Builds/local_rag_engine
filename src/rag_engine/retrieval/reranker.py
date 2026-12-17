import math

from sentence_transformers import CrossEncoder
from torch import nn

from rag_engine.core.config import get_settings
from rag_engine.core.schemas import RetrievedChunk


class Reranker:
    def __init__(
        self,
        model_name: str | None = None,
        threshold: float | None = None,
        top_n: int | None = None,
        model: CrossEncoder | None = None,
    ) -> None:
        settings = get_settings()
        resolved_model_name = (
            model_name if model_name is not None else settings.reranker_model
        )
        resolved_threshold = (
            threshold if threshold is not None else settings.rerank_threshold
        )
        resolved_top_n = top_n if top_n is not None else settings.rerank_top_n

        if not 0.0 <= resolved_threshold <= 1.0:
            raise ValueError("threshold must be between 0.0 and 1.0")

        if resolved_top_n <= 0:
            raise ValueError("top_n must be greater than 0")

        self.threshold = resolved_threshold
        self.top_n = resolved_top_n

        # Allow model injection so tests do not need to download the model.
        # CrossEncoder defaults to Sigmoid() for single-logit models; request
        # raw logits via Identity() so _sigmoid is only applied once.
        if model is None:
            self.model = CrossEncoder(
                resolved_model_name,
                activation_fn=nn.Identity(),
            )
        else:
            self.model = model

    @staticmethod
    def _sigmoid(logit: float) -> float:
        """Convert an unbounded logit into a probability in [0, 1]."""
        # Numerically stable sigmoid implementation.
        if logit >= 0:
            return 1.0 / (1.0 + math.exp(-logit))

        exp_logit = math.exp(logit)
        return exp_logit / (1.0 + exp_logit)

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
    ) -> tuple[list[RetrievedChunk], bool]:
        if not candidates:
            return [], False

        pairs = [
            (query, item.chunk.content)
            for item in candidates
        ]

        logits = self.model.predict(pairs)

        if len(logits) != len(candidates):
            raise ValueError(
                "The reranker model returned a different number of scores "
                "than the number of candidates."
            )

        already_activated = isinstance(
            getattr(self.model, "activation_fn", None),
            nn.Sigmoid,
        )

        for item, score in zip(candidates, logits):
            value = float(score)
            item.rerank_score = (
                value if already_activated else self._sigmoid(value)
            )

        ranked_results = sorted(
            candidates,
            key=lambda item: item.rerank_score
            if item.rerank_score is not None
            else 0.0,
            reverse=True,
        )

        results = ranked_results[: self.top_n]

        top_score = results[0].rerank_score
        is_confident = (
            top_score is not None
            and top_score >= self.threshold
        )

        return results, is_confident