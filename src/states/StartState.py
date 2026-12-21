"""Grammar state for the fixed opening of the JSON object."""

from pydantic import Field

from .State import State
from .FunctionNameState import FunctionNameState
from ..context import DecoderContext


class StartState(State):
    """Forces the fixed opening of the JSON object: `{\\n  "name": "`.

    This text never varies, so there is nothing for the model to choose
    here: at every position, exactly one token id (the next token of the
    pre-encoded prefix) is allowed.
    """

    prefix: list[int] = Field(default_factory=list)

    def __init__(self, context: DecoderContext) -> None:
        """Pre-encode the fixed opening text.

        Args:
            context: The shared decoder context for this prompt.
        """
        super().__init__(context=context)
        self.prefix = context.model.encode('{\n  "name": "')[0].tolist()

    def get_allowed_tokens(self, generated_tokens: list[int]) -> list[int]:
        """Return the next token of the fixed text, or [] once it is all written."""
        position = len(generated_tokens)

        if position >= len(self.prefix):
            return []

        return [self.prefix[position]]

    def update(self, generated_tokens: list[int]) -> State | None:
        """Hand off to FunctionNameState once the opening text is written."""
        if len(generated_tokens) >= len(self.prefix):
            return FunctionNameState(self.context, len(self.prefix))

        return None
