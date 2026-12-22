"""Per-token checks that depend only on a token's own text.

The value states (StringState, NumberState) used to test every one of
the ~151k vocabulary tokens against the value generated so far, at every
generation step. Most of that test depends only on the token itself, so
it is done here once per process (see context.build_token_cache), and
each step only looks at the small precomputed lists.
"""

# Characters that can appear in a JSON number, plus the single leading
# space NumberState tolerates before the value.
NUMBER_CHARS = frozenset("0123456789+-.eE ")

# Characters allowed right after a backslash in a JSON string. `u` is
# not included: \uXXXX escapes are not generated.
ESCAPE_CHARS = frozenset('"\\/bfnrt')


def is_string_token(text: str, open_escape: bool) -> bool:
    """Return True if text can be appended inside an open JSON string.

    The value generated so far is always a valid, still-open string body,
    so whether a token keeps it valid depends only on the token's text and
    on whether that value ends in an unfinished backslash escape.

    A token is rejected if it contains:
      - a raw control character (below U+0020, newlines and tabs
        included: JSON requires them escaped),
      - an unescaped `"`, which would close the string (tokens that
        close it are handled by split_at_closing_quote and StringState),
      - a backslash followed by a character that is not a JSON escape.

    A trailing backslash is accepted: the next token finishes the escape.

    Args:
        text: The token's decoded text.
        open_escape: Whether the string so far ends in an odd run of
            backslashes, i.e. the token's first character is escaped.

    Returns:
        True if appending text keeps the string valid and open.
    """
    if any(ord(char) < 0x20 for char in text):
        return False

    escaped = open_escape

    for char in text:
        if escaped:
            if char not in ESCAPE_CHARS:
                return False
            escaped = False
        elif char == "\\":
            escaped = True
        elif char == '"':
            return False

    return True


def split_at_closing_quote(
    text: str,
    open_escape: bool,
) -> tuple[str, str] | None:
    """Split a token at the unescaped quote that would close a string.

    The tokenizer often merges a string's last characters, its closing
    quote and what follows into one token, such as `)",` or `!"\n`. This
    finds that quote and checks that the part before it is valid string
    content.

    Args:
        text: The token's decoded text.
        open_escape: Whether the string so far ends in an unfinished
            backslash escape.

    Returns:
        (content, after) for the text before and after the closing quote,
        or None if the token has no unescaped quote, or if the content
        before it is not valid inside a string.
    """
    escaped = open_escape

    for index, char in enumerate(text):
        if escaped:
            escaped = False
        elif char == "\\":
            escaped = True
        elif char == '"':
            content = text[:index]

            if not is_string_token(content, open_escape):
                return None

            return content, text[index + 1:]

    return None


def is_number_token(text: str) -> bool:
    """Return True if text could ever be part of a JSON number value.

    This is only a pre-filter: NumberState still checks each of these
    tokens against the value generated so far. Any token with another
    character can never make a valid number prefix, so it is skipped.

    Args:
        text: The token's decoded text.

    Returns:
        True if every character of text can appear in a number value.
    """
    return bool(text) and all(char in NUMBER_CHARS for char in text)
