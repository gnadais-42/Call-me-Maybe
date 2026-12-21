"""Grammar state for a parameter name."""

from pydantic import Field

from .State import State
from .ParameterValuePrefixState import ParameterValuePrefixState
from ..context import DecoderContext
from ..trie import TokenTrie


class ParameterNameState(State):
    """Constrains generation to one of the function's remaining parameters.

    The trie is built fresh in __init__ from
    context.get_parameter_trie(), which already excludes any parameter
    name in context.generated_parameters -- this is what prevents the same
    parameter from being generated twice across a loop back from
    ParameterEndState.
    """

    parameter_trie: TokenTrie = Field(default_factory=TokenTrie)

    def __init__(self, context: DecoderContext, start_position: int) -> None:
        """Build the trie of the parameter names not generated yet.

        Args:
            context: The shared decoder context for this prompt.
            start_position: Index in the generated tokens where this name begins.
        """
        super().__init__(context=context, start_position=start_position)
        self.parameter_trie = context.get_parameter_trie()

    def get_allowed_tokens(self, generated_tokens: list[int]) -> list[int]:
        """Return the trie's valid next tokens after the name generated so far."""
        parameter_tokens = generated_tokens[self.start_position:]

        return self.parameter_trie.get_next_tokens(
            parameter_tokens
        )

    def update(self, generated_tokens: list[int]) -> State | None:
        """Record the parameter name and hand off to ParameterValuePrefixState
        once the name is complete.
        """
        parameter_tokens = generated_tokens[self.start_position:]

        if self.parameter_trie.is_terminal(parameter_tokens):
            parameter_name = self.context.model.decode(
                parameter_tokens
            )

            self.context.current_parameter = parameter_name

            return ParameterValuePrefixState(
                self.context,
                len(generated_tokens),
            )

        return None
