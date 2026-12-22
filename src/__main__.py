"""Command-line entry point: load the inputs, generate one function
call per prompt, and write the results.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from .errors import FunctionCallingError
from .context import build_token_cache
from .generation import generate_function_call
from .models import FunctionDefinition
from .parser import load_function_definitions, load_prompts
from llm_sdk import Small_LLM_Model

DEFAULT_FUNCTIONS_DEFINITION = "data/input/functions_definition.json"
DEFAULT_INPUT = "data/input/function_calling_tests.json"
DEFAULT_OUTPUT = "data/output/function_calls.json"


# Control characters that a JSON escape can produce but that no function
# argument needs. The model writes `\b` in a regex meaning a word
# boundary, but JSON reads `\b` as a backspace; turning such characters
# back into the escape text gives the value the model meant.
ESCAPE_TEXT_BY_CONTROL_CHAR = {"\b": "\\b", "\f": "\\f"}


def restore_escape_text(value: str) -> str:
    """Turn backspace and form feed characters back into `\\b` and `\\f`.

    Banning those escapes in the grammar does not work: the model then
    picks another escape, such as `\\n`, and loops. So it may write them,
    and they are turned back into text here.

    Args:
        value: A string value decoded from the generated JSON.

    Returns:
        The value with each backspace replaced by a backslash and `b`, and
        each form feed by a backslash and `f`.
    """
    for char, text in ESCAPE_TEXT_BY_CONTROL_CHAR.items():
        value = value.replace(char, text)

    return value


def normalize_parameters(
    function: FunctionDefinition | None,
    parameters: dict[str, Any],
) -> dict[str, Any]:
    """Give each parameter value the form its declared type implies.

    - The grammar may let the model write a "number" value without a
      fraction (`2`), which json.loads turns into an int. The subject's
      expected output writes numbers as floats (`2.0`), so every value of
      a "number" parameter is cast to float. "integer" values stay ints.
    - Backspace and form feed characters in strings are turned back into
      the `\\b` and `\\f` the model meant (see restore_escape_text).

    Args:
        function: The definition of the called function, or None if the
            name matches none of them (numbers are then left as is).
        parameters: The parameters decoded from the generated JSON.

    Returns:
        A new dict with the same keys and the normalized values.
    """
    normalized: dict[str, Any] = {}

    for name, value in parameters.items():
        parameter = function.parameters.get(name) if function else None
        is_number = parameter is not None and parameter.type == "number"

        if is_number and isinstance(value, int) and not isinstance(value, bool):
            normalized[name] = float(value)
        elif isinstance(value, str):
            normalized[name] = restore_escape_text(value)
        else:
            normalized[name] = value

    return normalized


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command line arguments for the function calling tool."""
    parser = argparse.ArgumentParser(
        prog="python -m src",
        description="Translate natural language prompts into structured "
        "function calls using constrained decoding.",
    )
    parser.add_argument(
        "--functions_definition",
        default=DEFAULT_FUNCTIONS_DEFINITION,
        help="Path to the function definitions JSON file.",
    )
    parser.add_argument(
        "--input",
        default=DEFAULT_INPUT,
        help="Path to the natural language prompts JSON file.",
    )
    parser.add_argument(
        "--output",
        default=DEFAULT_OUTPUT,
        help="Path to write the function calling results JSON file.",
    )
    return parser.parse_args(argv)


def run(argv: list[str] | None = None) -> int:
    """Load inputs, run generation for every prompt, write the output file.

    Returns:
        Process exit code: 0 on success, 1 on a handled, reported error.
    """
    args = parse_args(argv)

    try:
        functions = load_function_definitions(args.functions_definition)
        prompts = load_prompts(args.input)
    except FunctionCallingError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    try:
        model = Small_LLM_Model(device="cpu")
    except Exception as error:  # SDK init failures are not ours to predict
        print(f"Error: could not load the language model: {error}", file=sys.stderr)
        return 1

    # Built once and reused for every prompt: the vocabulary is identical
    # across the whole run, so this turns an O(num_prompts * vocab_size)
    # cost into O(vocab_size). See context.build_token_cache.
    token_cache = build_token_cache(model)

    functions_by_name = {function.name: function for function in functions}
    results: list[dict[str, Any]] = []

    for prompt in prompts:
        try:
            call = generate_function_call(model, functions, prompt, token_cache)
        except FunctionCallingError as error:
            print(
                f"Warning: skipping prompt {prompt!r} due to a generation "
                f"error: {error}",
                file=sys.stderr,
            )
            continue
        except Exception as error:  # never let one prompt crash the run
            print(
                f"Warning: skipping prompt {prompt!r} due to an unexpected "
                f"error ({type(error).__name__}): {error}",
                file=sys.stderr,
            )
            continue

        name = call.get("name")
        parameters = normalize_parameters(
            functions_by_name.get(name) if isinstance(name, str) else None,
            call.get("parameters", {}),
        )

        results.append(
            {
                "prompt": prompt,
                "name": name,
                "parameters": parameters,
            }
        )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        with output_path.open("w", encoding="utf-8") as file:
            json.dump(results, file, indent=2)
    except OSError as error:
        print(f"Error: could not write output file {args.output}: {error}", file=sys.stderr)
        return 1

    print(f"Wrote {len(results)} function call(s) to {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(run())
