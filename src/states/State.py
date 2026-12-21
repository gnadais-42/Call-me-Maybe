"""Abstract base class of every grammar state."""

from abc import ABC, abstractmethod

from pydantic import BaseModel

from ..context import DecoderContext


class State(BaseModel, ABC):
    """Base class for one node of the constrained JSON generation grammar.

    Every concrete state answers two questions about the tokens generated
    so far:

    - get_allowed_tokens: which token ids are grammatically valid as the
      next generated token, given this state?
    - update: has this state's segment of the grammar finished, and if so,
      which state should handle generation from here? Returns None while
      the state is still in progress.

    A state whose get_allowed_tokens returns an empty list with nothing
    left to force (see ParameterEndState) signals that generation is
    complete: there is nothing left the grammar permits, so the caller's
    generation loop should stop.

    Every state is a pydantic model. A subclass declares any extra data it
    keeps as fields (or PrivateAttr for internal bookkeeping), and its own
    __init__ passes the shared fields on to pydantic.

    Attributes:
        context: The shared decoder context for this prompt.
        start_position: Index in the generated tokens where this state's
            segment begins.
    """

    context: DecoderContext
    start_position: int = 0

    @abstractmethod
    def get_allowed_tokens(self, generated_tokens: list[int]) -> list[int]:
        """Return the token ids allowed as the next generated token."""

    @abstractmethod
    def update(self, generated_tokens: list[int]) -> "State | None":
        """Return the next state once this state's segment is complete."""
