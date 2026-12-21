"""Logit masking and token selection for constrained decoding."""

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel


class ConstrainedDecoder(BaseModel):
    """Applies grammar constraints to raw model logits.

    This is the actual "constrained decoding" step described in the
    project: given the logits the model produced for every token in its
    vocabulary, and the set of token ids the current grammar state allows,
    every disallowed token's logit is set to negative infinity so it can
    never be selected by an argmax (or any other sampling strategy applied
    afterwards).

    Both operations run on numpy arrays: a Python loop over the ~151k
    vocabulary entries at every generation step was a measurable part of
    each step's cost.
    """

    @staticmethod
    def mask_logits(
        logits: list[float],
        allowed_tokens: list[int],
    ) -> npt.NDArray[np.float64]:
        """Return a copy of logits with every disallowed entry set to -inf.

        Args:
            logits: Raw logits, one per vocabulary token id (index == id).
            allowed_tokens: Token ids permitted as the next token.

        Returns:
            A new array the same length as logits, safe to argmax over.
        """
        scores = np.asarray(logits, dtype=np.float64)
        allowed = np.asarray(allowed_tokens, dtype=np.int64)

        masked = np.full(scores.shape, -np.inf, dtype=np.float64)
        masked[allowed] = scores[allowed]

        return masked

    @staticmethod
    def select_token(masked_logits: npt.NDArray[np.float64]) -> int:
        """Return the id of the highest-scoring token (greedy decoding).

        Args:
            masked_logits: Logits after mask_logits.

        Returns:
            The token id with the largest masked logit.
        """
        return int(np.argmax(masked_logits))
