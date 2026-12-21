"""Grammar state for the fixed text before the first parameter name."""

from pydantic import Field

from .State import State
from .ParameterNameState import ParameterNameState
from ..context import DecoderContext


class ParameterPrefixState(State):
    """Forces the fixed text `    "` before a parameter's name.

    Only reached for the *first* parameter of an object; subsequent
    parameters are introduced by ParameterEndState forcing `,\\n    "`
    directly, to avoid duplicating this same fixed text in two places.
    """

    prefix: list[int] = Field(default_factory=list)

    def __init__(self, context: DecoderContext, start_position: int) -> None:
        """Pre-encode the fixed text before the first parameter name.

        Args:
            context: The shared decoder context for this prompt.
            start_position: Index in the generated tokens where this text begins.
        """
        super().__init__(context=context, start_position=start_position)
        self.prefix = context.model.encode('    "')[0].tolist()

    def get_allowed_tokens(self, generated_tokens: list[int]) -> list[int]:
        """Return the next token of the fixed text, or [] once it is all written."""
        position = len(generated_tokens) - self.start_position

        if position >= len(self.prefix):
            return []

        return [self.prefix[position]]

    def update(self, generated_tokens: list[int]) -> State | None:
        """Hand off to ParameterNameState once the fixed text is written."""
        position = len(generated_tokens) - self.start_position

        if position >= len(self.prefix):
            return ParameterNameState(
                self.context,
                len(generated_tokens),
            )

        return None
