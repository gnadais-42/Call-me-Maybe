"""Grammar state for the fixed text after the function name."""

from pydantic import Field

from .State import State
from ..context import DecoderContext
from .ParameterPrefixState import ParameterPrefixState
from .ParameterEndState import ParameterEndState


class SuffixState(State):
    """Forces the fixed text `",\\n  "parameters": {\\n` after the name.

    Once that text is done, generation either continues into the first
    parameter's name (ParameterPrefixState), or -- if the selected function
    takes no parameters at all -- jumps straight to ParameterEndState,
    which will see there is nothing left to generate and close the object.
    """

    suffix: list[int] = Field(default_factory=list)

    def __init__(self, context: DecoderContext, start_position: int) -> None:
        """Pre-encode the fixed text that follows the function name.

        Args:
            context: The shared decoder context for this prompt.
            start_position: Index in the generated tokens where this text begins.
        """
        super().__init__(context=context, start_position=start_position)
        self.suffix = context.model.encode('",\n  "parameters": {\n')[0].tolist()

    def get_allowed_tokens(self, generated_tokens: list[int]) -> list[int]:
        """Return the next token of the fixed text, or [] once it is all written."""
        position = len(generated_tokens) - self.start_position

        if position >= len(self.suffix):
            return []

        return [self.suffix[position]]

    def update(self, generated_tokens: list[int]) -> State | None:
        """Once the fixed text is written, go to the first parameter, or to
        ParameterEndState if the function takes no parameters.
        """
        position = len(generated_tokens) - self.start_position

        if position < len(self.suffix):
            return None

        function = self.context.selected_function

        if function is not None and function.parameters:
            return ParameterPrefixState(self.context, len(generated_tokens))

        return ParameterEndState(self.context, len(generated_tokens))
