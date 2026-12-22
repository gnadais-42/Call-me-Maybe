"""Grammar state for string parameter values."""

from .State import State
from .ParameterEndState import ParameterEndState
from ..context import DecoderContext
from ..token_filters import is_string_token, split_at_closing_quote

# Longest string value, in tokens, before the closing quote is forced. A
# small model decoding greedily can fall into a repetition loop inside a
# string (e.g. "aeiouA|aeiouI|aeiouA|..."), and nothing in the JSON
# grammar would ever end it. Capping the length guarantees the value
# still closes, so the output stays valid JSON and the run stays fast.
MAX_STRING_TOKENS = 64


class StringState(State):
    """Constrains generation to a valid JSON string, quotes included.

    The tokenizer rarely writes a string's quotes as tokens of their own:
    it merges them with their neighbours, as in ` "/` + `home` + ... +
    `.json` + `",\n`. Forcing a bare quote at either end therefore cuts
    a character off the value (`/home` became `home`, `(1, 2, 3)` lost its
    `)`) or makes the model keep writing instead of stopping. So this
    state writes both quotes itself, and accepts them inside merged tokens:

    - **Opening:** the first token must be an optional space and `"`,
      followed by valid string content (` "/`, `"Hello`, ` "`...), or by
      a closing quote right away for an empty string (` ""\n`).
    - **Content:** tokens that keep the string valid and open (see
      token_filters.is_string_token).
    - **Closing:** a token with an unescaped `"`, where the text before
      the quote is valid content and the text after it is a strict prefix
      of the fixed text that follows the value (`,\n    "` or
      `\n  }\n}`). That covers `"`, `",`, `)",\n`, `!"\n`, `}"\n`...
      ParameterEndState is told which part of the fixed text was already
      written, and writes only the rest.

    Any other token with an unescaped quote (`")`, `"> `...) is never
    allowed: it would close the string and then add text the grammar
    does not expect.
    """

    def __init__(
        self,
        context: DecoderContext,
        start_position: int,
    ) -> None:
        """Start a string value, right after the `":` that precedes it.

        Args:
            context: The shared decoder context for this prompt.
            start_position: Index in the generated tokens where this value
                begins (its opening quote is part of the value's tokens).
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
    def _string_body(value: str) -> str | None:
        """Return the text after the opening quote, or None before it.

        Args:
            value: The text generated since the value began, starting with
                an optional space and the opening quote.
        """
        quote = value.find('"')
        return None if quote == -1 else value[quote + 1:]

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
    def _closing_quote_index(body: str) -> int | None:
        """Return the index of the first unescaped quote in body, if any.

        Args:
            body: The text generated since the string's opening quote.

        Returns:
            The index of the quote that closes the string, or None while
            the string is still open.
        """
        escaped = False

        for index, char in enumerate(body):
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                return index

        return None

    def _closes(self, text: str, open_escape: bool, end_text: str) -> bool:
        """Return True if text may close the string right now.

        Args:
            text: A token's text, appended inside the open string.
            open_escape: Whether the string so far ends in an unfinished
                escape.
            end_text: The fixed text that follows this value.

        Returns:
            True if text has a closing quote, valid content before it, and
            a strict prefix of end_text after it. A strict prefix leaves
            ParameterEndState at least one token to write.
        """
        parts = split_at_closing_quote(text, open_escape)

        if parts is None:
            return False

        after = parts[1]
        return len(after) < len(end_text) and end_text.startswith(after)

    def _opens(self, text: str, end_text: str) -> bool:
        """Return True if text may be the string's first token.

        Args:
            text: A token's text.
            end_text: The fixed text that follows this value.

        Returns:
            True if text is an optional space and `"`, then either valid
            string content or a closing quote (see _closes).
        """
        if text.startswith(' "'):
            rest = text[2:]
        elif text.startswith('"'):
            rest = text[1:]
        else:
            return False

        if '"' in rest:
            return self._closes(rest, False, end_text)

        return is_string_token(rest, open_escape=False)

    def get_allowed_tokens(
        self,
        generated_tokens: list[int],
    ) -> list[int]:
        """Return every token that keeps the value a valid JSON string.

        Args:
            generated_tokens: All tokens generated so far for this prompt.

        Returns:
            Token ids allowed next: opening tokens for the first token;
            afterwards, tokens that keep the string open, plus the tokens
            that close it when not in the middle of an escape.
        """
        cache = self.context.token_cache
        end_text = self.context.get_parameter_end_text()
        body = self._string_body(self._value_text(generated_tokens))

        if body is None:
            return [
                token_id
                for token_id in cache.quote_token_ids
                if self._opens(self.context.get_token_text(token_id), end_text)
            ]

        open_escape = self._has_open_escape(body)
        closing = [
            token_id
            for token_id in cache.quote_token_ids
            if self._closes(
                self.context.get_token_text(token_id), open_escape, end_text
            )
        ]

        # Length cap reached: close the string now (see MAX_STRING_TOKENS),
        # with a token that adds no more content before its quote.
        # Mid-escape, the escape is finished first, through the normal path.
        value_length = len(self._get_value_tokens(generated_tokens))
        if value_length >= MAX_STRING_TOKENS and not open_escape:
            return [
                token_id
                for token_id in closing
                if self.context.get_token_text(token_id).startswith('"')
            ]

        # Which tokens keep the string open depends only on each token's
        # text and on whether an escape is open, so both lists were built
        # once for the whole vocabulary (see token_filters.is_string_token).
        allowed = list(
            cache.string_token_ids_after_escape
            if open_escape
            else cache.string_token_ids
        )
        allowed.extend(closing)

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
        body = self._string_body(self._value_text(generated_tokens))

        if body is None:
            return None

        quote_index = self._closing_quote_index(body)

        if quote_index is None:
            return None

        # Text a merged closing token already wrote after the quote,
        # e.g. ",\n" for `)",\n`: ParameterEndState must not write it again.
        return ParameterEndState(
            self.context,
            len(generated_tokens),
            already_emitted=body[quote_index + 1:],
        )
