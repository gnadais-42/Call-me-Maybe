"""Per-prompt decoding state, and the vocabulary cache built once per run."""

import json

from pydantic import BaseModel, ConfigDict, Field

from .models import FunctionDefinition
from .token_filters import is_number_token, is_string_token
from .trie import TokenTrie
from llm_sdk import Small_LLM_Model


class TokenCache(BaseModel):
    """Everything about the vocabulary that never changes during a run.

    Attributes:
        token_text: Token id -> its decoded text.
        token_ids_by_text: Decoded text -> every token id with that text.
        string_token_ids: Tokens that may be appended inside an open JSON
            string (see token_filters.is_string_token).
        string_token_ids_after_escape: The same, when the string so far
            ends in an unfinished backslash escape.
        number_token_ids: Tokens made only of number characters, the only
            candidates NumberState needs to check.
        quote_token_ids: Tokens containing a `"`, the only candidates
            that can open or close a string value.
    """

    token_text: dict[int, str]
    token_ids_by_text: dict[str, list[int]]
    string_token_ids: list[int]
    string_token_ids_after_escape: list[int]
    number_token_ids: list[int]
    quote_token_ids: list[int]


def build_token_cache(model: Small_LLM_Model) -> TokenCache:
    """Decode and classify every token in the vocabulary, once.

    This calls decode() once per vocabulary entry (about 151k for Qwen3)
    and runs the per-token checks of token_filters on each one. The
    vocabulary never changes across prompts, so this is meant to be called
    *once per process* and its result passed into every DecoderContext.
    The value states then only read precomputed lists at each generation
    step, instead of re-testing the whole vocabulary every time.

    Returns:
        The vocabulary cache shared by every prompt of the run.
    """
    path_to_file = model.get_path_to_vocab_file()

    with open(path_to_file, encoding="utf-8") as file:
        vocabulary = json.load(file)

    token_text: dict[int, str] = {}
    token_ids_by_text: dict[str, list[int]] = {}
    string_token_ids: list[int] = []
    string_token_ids_after_escape: list[int] = []
    number_token_ids: list[int] = []
    quote_token_ids: list[int] = []

    for token_id in vocabulary.values():
        text = model.decode([token_id])
        token_text[token_id] = text
        token_ids_by_text.setdefault(text, []).append(token_id)

        if is_string_token(text, open_escape=False):
            string_token_ids.append(token_id)

        if is_string_token(text, open_escape=True):
            string_token_ids_after_escape.append(token_id)

        if is_number_token(text):
            number_token_ids.append(token_id)

        if '"' in text:
            quote_token_ids.append(token_id)

    return TokenCache(
        token_text=token_text,
        token_ids_by_text=token_ids_by_text,
        string_token_ids=string_token_ids,
        string_token_ids_after_escape=string_token_ids_after_escape,
        number_token_ids=number_token_ids,
        quote_token_ids=quote_token_ids,
    )


class DecoderContext(BaseModel):
    """Shared state and helpers used by every state in the state machine.

    One DecoderContext (and therefore one StateMachine) is created per
    natural language prompt. It owns:

    - the model handle,
    - the vocabulary cache (decoded text of every token, the reverse
      mapping, and the precomputed string/number token lists). Callers
      processing more
      than one prompt should build this once via build_token_cache() and
      pass it in via `token_cache`, rather than let each DecoderContext
      rebuild it redundantly (see build_token_cache's docstring),
    - the function selected so far (if any), and
    - which parameter is currently being generated and which parameters
      are already complete, so the grammar can decide whether to loop
      back for another parameter or close the JSON object.
    """

    # Small_LLM_Model is the SDK's own class, which pydantic cannot build a
    # schema for: arbitrary types are only checked with isinstance().
    model_config = ConfigDict(arbitrary_types_allowed=True)

    model: Small_LLM_Model
    functions: list[FunctionDefinition]
    token_cache: TokenCache
    selected_function: FunctionDefinition | None = None
    current_parameter: str | None = None
    generated_parameters: set[str] = Field(default_factory=set)

    def __init__(
        self,
        model: Small_LLM_Model,
        functions: list[FunctionDefinition],
        token_cache: TokenCache | None = None,
    ) -> None:
        """Set up the decoding state for one prompt.

        Args:
            model: The loaded language model.
            functions: Every function the model may call.
            token_cache: The vocabulary cache shared across prompts. Built
                here when None.
        """
        if token_cache is None:
            token_cache = build_token_cache(model)

        super().__init__(
            model=model,
            functions=functions,
            token_cache=token_cache,
        )

    def get_function_trie(self) -> TokenTrie:
        """Build a trie over every candidate function's name (in tokens)."""
        trie = TokenTrie()

        for function in self.functions:
            encoded: list[int] = self.model.encode(function.name)[0].tolist()
            trie.insert(encoded)

        return trie

    def get_function(self, function_tokens: list[int]) -> FunctionDefinition | None:
        """Resolve generated name tokens back to a FunctionDefinition."""
        name = self.model.decode(function_tokens)

        for function in self.functions:
            if function.name == name:
                return function

        return None

    def get_parameter_trie(self) -> TokenTrie:
        """Build a trie over the parameters not yet generated.

        Excluding already-generated parameter names here is what prevents
        the model from producing the same parameter twice: once a name has
        been consumed (tracked in generated_parameters), it simply stops
        being a valid path through this trie.
        """
        trie = TokenTrie()

        if self.selected_function is None:
            return trie

        remaining = set(self.selected_function.parameters) - self.generated_parameters

        for name in remaining:
            tokens = self.model.encode(name)[0].tolist()
            trie.insert(tokens)

        return trie

    def get_token_text(self, token_id: int) -> str:
        """Return the cached decoded text for a single token id."""
        return self.token_cache.token_text[token_id]

    def get_token_ids(self, text: str) -> list[int]:
        """Return every token id whose decoded text matches exactly.

        Returns an empty list if no token decodes to exactly this text.
        Used by states that need to force a specific literal (e.g. the
        closing quote of a string) without hardcoding a token id.
        """
        return self.token_cache.token_ids_by_text.get(text, [])

    def get_parameter_end_text(self) -> str:
        """Return the fixed text that follows a just-completed parameter value.

        This mirrors the decision ParameterEndState makes, but as a pure
        query with no side effects, so states without a natural terminator
        character (currently only NumberState) can preview it and offer it
        as an explicit "stop here" option alongside "keep extending the
        value" -- letting the model's own logits choose between them.
        """
        function = self.selected_function

        if function is None:
            return "\n  }\n}"

        done = set(self.generated_parameters)
        if self.current_parameter is not None:
            done.add(self.current_parameter)

        remaining = set(function.parameters) - done

        return ',\n    "' if remaining else "\n  }\n}"

    def decode_tokens(self, tokens: list[int]) -> str:
        """Decode a sequence of generated tokens into text.

        Used to reconstruct the JSON produced so far, both mid-generation
        (to check e.g. "is this a valid number prefix?") and at the end
        (to get the final JSON string to parse).
        """
        result = ""

        for token in tokens:
            result += self.model.decode([token])

        return result
