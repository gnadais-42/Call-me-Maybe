*This project has been created as part of the 42 curriculum by gnadais-.*

# call me maybe — Function calling via constrained decoding

## Description

This project turns natural language requests ("What is the sum of 2 and 3?")
into structured function calls (`{"name": "fn_add_numbers", "parameters":
{"a": 2.0, "b": 3.0}}`) using a small local LLM (Qwen/Qwen3-0.6B). Rather
than hoping the model produces valid JSON when prompted, generation is
driven token by token through a grammar-aware state machine that restricts,
at every step, which tokens the model is even allowed to choose from. The
result is always syntactically valid JSON that matches the function
definitions, however unreliable the model would be on its own.

## Instructions

Requires Python 3.10+ and [uv](https://docs.astral.sh/uv/). The school's
`llm_sdk/` package and the `data/input/` files are committed with the
project, as the subject requires; only `data/output/` is git-ignored.

```bash
# 1. Install dependencies (also installs the local llm_sdk package).
make install        # runs `uv sync`

# 2. Run against the files in data/input/.
make run            # runs `uv run python -m src`

# Or with explicit paths:
uv run python -m src \
  --functions_definition data/input/functions_definition.json \
  --input data/input/function_calling_tests.json \
  --output data/output/function_calls.json
```

Every argument is optional; the defaults are the paths shown above. The
first run downloads the Qwen3-0.6B weights from Hugging Face.

Other Makefile targets: `make debug` (runs under pdb), `make lint` /
`make lint-strict` (flake8 + mypy), `make clean` (removes caches and
`data/output/`). The linters skip `llm_sdk/`, which is provided as-is.

## Algorithm explanation

Generation is driven by a `StateMachine` (`src/state_machine.py`) whose
current `State` (`src/states/`) decides, at every generated token, exactly
which token ids are grammatically legal right now (`get_allowed_tokens`)
and whether the current grammar segment is finished (`update`). The main
loop (`src/generation.py`) repeats:

1. Ask the current state which token ids are legal.
2. If exactly one token is legal, append it without calling the model.
3. Otherwise ask the model (`get_logits_from_input_ids`) for logits over
   its whole vocabulary.
4. Set every illegal token's logit to `-inf` (`ConstrainedDecoder`, with
   numpy).
5. Pick the highest-scoring legal token (argmax over the masked logits).
6. Append it, let the state machine advance, and repeat.

The loop stops when the current state has nothing left it permits. At that
point the generated tokens already form one complete, valid JSON object,
by construction rather than by luck.

The states run in this order, looping back to `ParameterNameState` once
per remaining parameter:

```text
StartState                 {\n  "name": "
FunctionNameState          fn_add_numbers
SuffixState                ",\n  "parameters": {\n
ParameterPrefixState           "
ParameterNameState         a
ParameterValuePrefixState  ":
NumberState / StringState / BooleanState   the value
ParameterEndState          ,\n    "   (next parameter)   or   \n  }\n}   (done)
```

States fall into three groups:

- **Fixed text** (`StartState`, `SuffixState`, `ParameterPrefixState`,
  `ParameterValuePrefixState`, `ParameterEndState`): the JSON punctuation
  around the values never varies, so exactly one token id is legal at each
  position: the next token of a pre-encoded literal.
- **Closed vocabulary via `TokenTrie`** (`FunctionNameState`,
  `ParameterNameState`, `BooleanState`): the model must choose among a
  small, known set of strings (function names, the parameter names not
  generated yet, `true`/`false`). The trie allows exactly the paths of
  valid entries; the model's own logits, masked to those paths, decide
  which one is taken.
- **Grammar-checked free text** (`NumberState`, `StringState`): there is no
  small fixed set of valid numbers or strings, so each candidate token is
  checked instead: would appending its text keep the value a valid JSON
  number or string? Only tokens that pass are allowed.

A `DecoderContext` (`src/context.py`) is shared by every state for one
prompt. It tracks which function was selected and which parameters have
already been generated, so the grammar knows whether to loop back for
another parameter or close the object. It also holds the vocabulary cache
(`TokenCache`), built once per run: the decoded text of all ~151k tokens,
and the precomputed lists of tokens that can appear inside a string or a
number (`src/token_filters.py`).

Choosing *which* function and *which* argument values is still entirely
the model's decision: the grammar only restricts the set of tokens on
offer, and the masked logits are what the model picks from.
`build_function_selection_prompt` (`src/prompt.py`) gives the model the
user's request and every function's name, description and parameter types
before generation starts.

### Supported parameter types

| Type | Generated as |
| --- | --- |
| `string` | a JSON string, with escapes checked |
| `number` | a JSON number, written as a float (`2.0`) |
| `integer` | a JSON number with no fraction or exponent (`3`) |
| `boolean` | `true` or `false` |

A function definition with any other type (for example `array` or
`object`), or one that is otherwise invalid, is skipped with a warning
that names the function and the problem; the other functions are still
used. The program only stops, with a clear `Error:` message, if no valid
function is left, or if an input file is missing, unreadable, not valid
JSON or not a JSON array.

## Design decisions

- **One `DecoderContext`/`StateMachine` per prompt.** Function selection
  and parameter bookkeeping (`selected_function`, `generated_parameters`)
  are per-request state; creating them fresh avoids any leakage between
  prompts. Only the vocabulary cache, which never changes, is shared.
- **Every class is a pydantic model**, as the subject requires: the data
  models (`FunctionDefinition`, `Parameter`, `ReturnType`, `FunctionCall`,
  `TokenCache`) and also `DecoderContext`, `StateMachine`,
  `ConstrainedDecoder`, `TokenTrie`, `TrieNode` and every `State`. Each
  class declares its attributes as fields (or `PrivateAttr` for internal
  bookkeeping) and keeps a positional `__init__`, so states are still
  created as `StringState(context, start)`. The only exceptions are the
  error classes in `src/errors.py`: an exception must inherit from
  `Exception`, which conflicts with `BaseModel`.
- **Numbers need an explicit "stop" option.** A JSON number has no
  terminating character: `4` is already a complete number, but so is
  `42`. So once the value is complete, `NumberState` also offers the first
  token of whatever comes next (a comma or the closing braces) and lets
  the model's logits decide whether to keep extending the number or stop.
- **Strings open and close with merged tokens.** Qwen's tokenizer
  rarely writes a string's quotes as tokens of their own: it writes
  ` "/` + `home` + ... + `.json` + `",\n`, or `(1, 2, 3` + `)",\n`.
  Forcing a bare quote at either end cut characters off the value
  (`/home/...` came out as `home/...`, the `)` was lost) or made the model
  keep writing instead of stopping. So `StringState` writes both quotes
  itself: its first token is an optional space and `"` followed by
  content, and it may close with any token whose text is valid content,
  then `"`, then the start of the fixed text that comes next.
  `ParameterEndState` only forces the rest. Any other token containing an
  unescaped quote is never allowed. A 64-token cap per string
  (`MAX_STRING_TOKENS`) forces the string closed as a safety net.
- **Per-token checks run once, not at every step.** Whether a token can
  appear inside a string or a number depends only on its own text, so
  those checks run once at startup (`token_filters.py`), and each step
  only reads the precomputed lists.
- **Validate types when loading.** `Parameter.type` only accepts the four
  types the grammar can generate, so an unsupported type is found and
  reported before the model is even loaded, instead of failing halfway
  through a call.
- **Number values are cast to `float` when writing the output.** The model
  may write `2` for a `number` parameter, which `json.loads` reads as an
  int; the output writes `2.0`, like the subject's example. `integer`
  values stay ints.
- **`\b` and `\f` in strings are turned back into text.** In a regex the
  model writes `\b` for a word boundary, but JSON reads `\b` as a
  backspace character. No function argument needs a backspace or a form
  feed, so when writing the output those two characters become a
  backslash followed by `b` or `f`, which is what the model meant: the
  numbers prompt's regex comes out as `(\\b[0-9]+)\\b` and works with
  `re.sub`. Banning the escapes in the grammar instead was tried and
  failed: the model then chose `\n` and looped.
- **One failing prompt never stops the run.** Any error while generating
  one prompt is reported as a warning and that prompt is skipped.

## Performance analysis

- **Valid JSON is structural, not probabilistic.** Every token emitted is
  one the grammar allowed; no path through the state machine leads to an
  unparseable result. `generate_function_call` still checks the final
  `json.loads` and raises `GenerationError` instead of crashing, in case
  of a tokenizer edge case.
- **Measured with the real model** (Qwen3-0.6B on CPU, under WSL): the 11
  prompts in `data/input/` take about 2 minutes in total, inside the
  subject's 5-minute limit, and all 11 results are correct.
- **Where the time goes.** About 70% of the time is the model's forward
  passes. Each call to `get_logits_from_input_ids` processes the whole
  prompt again (the SDK keeps no cache between calls), so each decision
  costs about 1.5 s and grows with the prompt length.
- **What made it faster:**
  - Skipping the model call when only one token is legal. Most of the
    output is fixed punctuation (`{\n  "name": "`, the parameter
    prefixes, the closing braces), where there is no decision to make.
  - Precomputing the string and number token lists, and masking with
    numpy. Before, every step tested all ~151k tokens in pure Python;
    Python overhead per prompt went from about 9 s to about 0.2 s.
- **Safety caps:** `MAX_GENERATED_TOKENS` (512) in `src/generation.py`
  guarantees that a prompt can never run forever; it raises
  `GenerationError`, which is caught per prompt. `MAX_STRING_TOKENS` (64)
  closes a string that runs too long.
- **Accuracy** depends on the model matching the request to the right
  function and values. Constrained decoding guarantees the *shape* of the
  output, not its meaning.

## Challenges faced

- **Numbers have no terminator.** Leaving `NumberState` as soon as the
  value was valid stopped every number after its first digit. Fixed with
  the explicit "stop" option described above.
- **Missing opening quote for string values.** `ParameterValuePrefixState`
  originally forced `": ` for every type, and `StringState` only ever
  emits the closing quote, so strings came out unbalanced. Fixed by making
  the prefix type-aware: `": "` for strings.
- **Invalid escapes weren't rejected.** The escape check only looked at
  the trailing backslashes of the candidate, which "resolve" as soon as
  any character follows, so `\x` got through. Fixed by scanning the escape
  state from the start of the value.
- **A missing case in the exponent grammar.** Valid numbers like `1e+5`
  were rejected because digits after the exponent sign weren't handled.
- **A regex that didn't work.** The numbers prompt's regex came out as
  `\b...` in JSON, which is a backspace, not a word boundary. Banning the
  escape made the model pick `\n` and loop, so the fix restores the text
  when writing the output instead (see Design decisions).
- **Regex prompts never finished.** Two problems in a row:
  - `StringState` accepted tokens with a quote *inside* them, such as
    `",`. The model closed the string in its own eyes, the grammar didn't,
    and generation ran on to the 512-token cap.
  - Banning those tokens made it worse. With only a bare `"` left to close
    a string, and the model ranking it very low, the model kept writing
    and looped (`([aeiou])|([aeiou])|...`).

  The fix was to allow exactly the merged closing tokens that match the
  fixed text that follows (see Design decisions).
- **Slow runs.** A first full run of the 11 prompts was stopped after 26
  minutes. Profiling showed two costs: the model's forward passes, and
  pure-Python scans of the whole vocabulary at every step. The second
  one was removed by precomputing the token lists.
- **An empty `llm_sdk` install.** `.gitignore` used to ignore `llm_sdk/`,
  and the build backend (hatchling) applies `.gitignore` when building
  the local package, so `uv sync` installed an empty `llm_sdk`. Only
  `data/output/` is ignored now.
- **Known limitations, not fixed:**
  - If one function's name is a strict prefix of another's (`fn_add` and
    `fn_add_numbers`), `FunctionNameState` commits to the shorter name as
    soon as it is complete.
  - Text is decoded one token at a time, and some tokens are only part of
    a multi-byte UTF-8 character, so non-ASCII text such as accented
    names can come out wrong.

## Testing strategy

There is no automated test suite. The project was tested by running it:

- **The official prompts:** `make run` on the 11 prompts in `data/input/`,
  checking `data/output/function_calls.json` by hand after every change.
- **Edge-case input files:** extra definition and prompt files covering
  negative and large numbers, decimals, `integer` parameters, booleans, a
  function with no parameters, non-ASCII text, unsupported types
  (`array`, `object`), definitions with missing fields, and missing,
  empty or malformed input files.
- **Consistency checks:** when the per-token string checks were moved to
  startup, a script compared the precomputed lists with the old per-step
  checks over the whole vocabulary; they allow exactly the same tokens.
- **Token-by-token traces:** small driver scripts printed each generated
  token, the active state and the allowed set, which is how the
  regex-looping bug was diagnosed. `debug/inspect_negative_numbers.py` is
  one of them.
- **Static checks:** `make lint` and `make lint-strict` (flake8 and mypy
  `--strict`) pass on `src/`.

## Example usage

```bash
$ make run
Wrote 11 function call(s) to data/output/function_calls.json
```

Given `data/input/function_calling_tests.json` containing, among others:

```json
[
  { "prompt": "What is the sum of 2 and 3?" },
  { "prompt": "Reverse the string 'hello'" },
  { "prompt": "Replace all vowels in 'Programming is fun' with asterisks" }
]
```

`data/output/function_calls.json` contains:

```json
[
  {
    "prompt": "What is the sum of 2 and 3?",
    "name": "fn_add_numbers",
    "parameters": { "a": 2.0, "b": 3.0 }
  },
  {
    "prompt": "Reverse the string 'hello'",
    "name": "fn_reverse_string",
    "parameters": { "s": "hello" }
  },
  {
    "prompt": "Replace all vowels in 'Programming is fun' with asterisks",
    "name": "fn_substitute_string_with_regex",
    "parameters": {
      "source_string": "Programming is fun",
      "regex": "([aeiouAEIOU])",
      "replacement": "*****"
    }
  }
]
```

A function with an unsupported type is reported and skipped:

```text
Warning: skipping function 'fn_matrix': parameter 'm' has unsupported type 'array'
```

## Resources

- [JSON specification (RFC 8259)](https://www.rfc-editor.org/rfc/rfc8259)
- [Qwen3-0.6B model card](https://huggingface.co/Qwen/Qwen3-0.6B)
- [Pydantic documentation](https://docs.pydantic.dev/)
- [PEP 257, docstring conventions](https://peps.python.org/pep-0257/)
- Background reading on constrained / structured generation for LLMs
  (grammar- and schema-constrained decoding, as in Outlines or llama.cpp's
  GBNF grammars), for concepts only: no external decoding library is used.

**How AI was used:** Claude (Anthropic) was used throughout this project
as a reviewer and pair-programmer:

- finding and explaining bugs in the state machine (the missing
  parameter loop/close logic in `ParameterEndState`, the number
  termination in `NumberState`, the missing string opening quote, and the
  escape and exponent bugs);
- suggesting the `TokenTrie` approach for closed sets (function and
  parameter names, booleans);
- reviewing the project against the subject;
- fixing the `.gitignore` and lint setup;
- profiling and speeding up generation (precomputed token lists, numpy
  masking);
- diagnosing and fixing the regex prompts that never finished;
- adding `integer` support, skipping unsupported functions, casting
  numbers to floats, and the default output filename;
- writing missing docstrings and moving every class onto pydantic.

Every change was reviewed, run against the real model and understood
before being kept.
