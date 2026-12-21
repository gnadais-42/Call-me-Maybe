"""Grammar state for the fixed text after a parameter value."""

from pydantic import Field, PrivateAttr

from .State import State
from ..context import DecoderContext
from ..errors import GenerationError


class ParameterEndState(State):
    """Reached right after one parameter's value has been fully generated
    (or immediately after "parameters": { if the function takes none).

    This state needs no input from the model to decide what happens next:
    given the function's full parameter schema and which parameter names
    have already been generated, there are exactly two possibilities, and
    both are fixed strings:

    - parameters remain -> force `,\\n    "` and hand off to a fresh
      ParameterNameState for the next one.
    - none remain -> force `\\n  }\\n}` to close "parameters" and the
      outer object, and finish. get_allowed_tokens() then returns []
      once that closing text is fully emitted, which is the generation
      loop's signal that there is nothing left the grammar permits.

    StringState may close a value with a merged token such as `",` that
    already contains the start of that fixed text; only the rest is
    forced here (see `already_emitted`).
    """

    forced: list[int] = Field(default_factory=list)
    _has_remaining_parameters: bool = PrivateAttr(default=False)

    def __init__(
        self,
        context: DecoderContext,
        start_position: int,
        already_emitted: str = "",
    ) -> None:
        """Mark the current parameter done and prepare the fixed text.

        Args:
            context: The shared decoder context for this prompt.
            start_position: Index in the generated tokens where this
                state's forced text begins.
            already_emitted: The beginning of the fixed text that the
                previous state's last token already wrote.

        Raises:
            GenerationError: If already_emitted is not a prefix of the
                fixed text, which would mean a grammar bug upstream.
        """
        super().__init__(context=context, start_position=start_position)

        if context.current_parameter is not None:
            context.generated_parameters.add(context.current_parameter)
            context.current_parameter = None

        forced_text = context.get_parameter_end_text()
        self._has_remaining_parameters = forced_text != "\n  }\n}"

        if not forced_text.startswith(already_emitted):
            raise GenerationError(
                f"Text {already_emitted!r} emitted after a value does not "
                f"start the expected {forced_text!r}."
            )

        remaining_text = forced_text[len(already_emitted):]
        self.forced = (
            context.model.encode(remaining_text)[0].tolist()
            if remaining_text
            else []
        )

    def get_allowed_tokens(self, generated_tokens: list[int]) -> list[int]:
        """Return the next token of the fixed text, or [] once it is all written."""
        position = len(generated_tokens) - self.start_position

        if position >= len(self.forced):
            return []

        return [self.forced[position]]

    def update(self, generated_tokens: list[int]) -> State | None:
        """Loop back to ParameterNameState if parameters remain.

        Returns:
            The next ParameterNameState, or None while the fixed text is
            in progress or when no parameter remains (generation is over).
        """
        position = len(generated_tokens) - self.start_position

        if position < len(self.forced):
            return None

        if not self._has_remaining_parameters:
            return None

        # Imported here rather than at module level to break the import
        # cycle: ParameterNameState -> ParameterValuePrefixState ->
        # StringState/NumberState/BooleanState -> ParameterEndState.
        from .ParameterNameState import ParameterNameState

        return ParameterNameState(self.context, len(generated_tokens))
