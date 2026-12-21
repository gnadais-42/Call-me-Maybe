"""Grammar state for string parameter values."""

from .State import State
from .ParameterEndState import ParameterEndState
from ..context import DecoderContext

# Longest string value, in tokens, before the closing quote is forced. A
# small model decoding greedily can fall into a repetition loop inside a
# string (e.g. "aeiouA|aeiouI|aeiouA|..."), and nothing in the JSON
# grammar would ever end it. Capping the length guarantees the value
# still closes, so the output stays valid JSON and the run stays fast.
MAX_STRING_TOKENS = 64


class StringState(State):
    """Constrains generation to a valid JSON string.

    Unlike NumberState, a string has a natural terminator: an unescaped
    closing quote. "Stop" is therefore offered as one more allowed token
    at every step (once not mid-escape).

    The closing quote can come in two forms:

    - the bare `"` token, after which ParameterEndState writes the fixed
      text that follows the value (`,\\n    "` or `\\n  }\\n}`);
    - a merged token such as `",` or `",\\n`: the quote plus the *start*
      of that same fixed text. The tokenizer usually writes the end of a
      JSON string this way, so the model ranks these tokens far above the
      bare `"`. Offering only the bare quote made the model keep writing
      instead of stopping (e.g. "([aeiou])|([aeiou])|..." until the cap).
      ParameterEndState is then told which part of the fixed text was
      already emitted, and writes only the rest.

    Any other token containing an unescaped quote (`")`, `">`, ...) is
    never allowed: it would close the string and then add text the
    grammar does not expect.
    """

    def __init__(
        self,
        context: DecoderContext,
        start_position: int,
    ) -> None:
        """Start a string value, right after its opening quote.

        Args:
            context: The shared decoder context for this prompt.
            start_position: Index in the generated tokens where this value begins.
        """
        super().__init__(context=context, start_position=start_position)

    def _get_value_tokens(
        self,
        generated_tokens: list[int],
    ) -> list[int]:
        """Return the tokens generated since the value began."""
        return generated_tokens[self.start_position:]

    def _value_text(
        self,
        generated_tokens: list[int],
    ) -> str:
        """Return the decoded text of the value generated so far."""
        tokens = self._get_value_tokens(generated_tokens)
        return self.context.decode_tokens(tokens)

    @staticmethod
    def _has_open_escape(value: str) -> bool:
        """Return True if value ends in an odd number of backslashes, meaning
        an escape is still waiting for its character.
        """
        backslashes = 0

        for char in reversed(value):
            if char != "\\":
                break

            backslashes += 1

        return backslashes % 2 == 1

    @staticmethod
    def _closing_quote_index(value: str) -> int | None:
        """Return the index of the first unescaped quote in value, if any.

        Args:
            value: The text generated since the string's opening quote.

        Returns:
            The index of the quote that closes the string, or None while
            the string is still open.
        """
        escaped = False

        for index, char in enumerate(value):
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                return index

        return None

    def _get_closing_tokens(self) -> list[int]:
        """Return every token that may close the string right now.

        That is the bare `"` token(s), plus each token whose text is `"`
        followed by a non-empty, *strict* prefix of the fixed text that
        comes after this value. A strict prefix leaves ParameterEndState
        at least one token to write, so the hand-off works the same way
        as after a bare quote.

        Returns:
            Token ids that end the string value.
        """
        end_text = self.context.get_parameter_end_text()
        closing = list(self.context.get_token_ids('"'))

        for length in range(1, len(end_text)):
            closing.extend(self.context.get_token_ids('"' + end_text[:length]))

        return closing

    def get_allowed_tokens(
        self,
        generated_tokens: list[int],
    ) -> list[int]:
        """Return every token that keeps the value a valid JSON string.

        Args:
            generated_tokens: All tokens generated so far for this prompt.

        Returns:
            Token ids allowed next: tokens that keep the string open, plus
            the closing tokens when not in the middle of an escape.
        """
        current = self._value_text(generated_tokens)
        open_escape = self._has_open_escape(current)

        # Length cap reached: close the string now (see MAX_STRING_TOKENS).
        # Mid-escape, the escape is finished first, through the normal path.
        value_length = len(self._get_value_tokens(generated_tokens))
        if value_length >= MAX_STRING_TOKENS and not open_escape:
            return self._get_closing_tokens()

        # Which tokens keep the string valid depends only on each token's
        # text and on whether an escape is open, so both lists were built
        # once for the whole vocabulary (see token_filters.is_string_token).
        # Copied, because the closing tokens are appended below.
        cache = self.context.token_cache
        allowed = list(
            cache.string_token_ids_after_escape
            if open_escape
            else cache.string_token_ids
        )

        if not open_escape:
            allowed.extend(self._get_closing_tokens())

        return allowed

    def update(
        self,
        generated_tokens: list[int],
    ) -> State | None:
        """Hand off to ParameterEndState once the closing quote is out.

        Args:
            generated_tokens: All tokens generated so far for this prompt.

        Returns:
            A ParameterEndState once the string is closed, else None.
        """
        value = self._value_text(generated_tokens)
        quote_index = self._closing_quote_index(value)

        if quote_index is None:
            return None

        # Text a merged closing token already wrote after the quote,
        # e.g. "," for `",`: ParameterEndState must not write it again.
        return ParameterEndState(
            self.context,
            len(generated_tokens),
            already_emitted=value[quote_index + 1:],
        )
