"""Loading and validation of the input JSON files."""

import json
import sys
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from .errors import InputFileError
from .models import FunctionDefinition


def _describe_invalid_function(
    index: int,
    entry: Any,
    error: ValidationError,
) -> str:
    """Build a one-line warning for a function definition that was skipped.

    Args:
        index: Position of the entry in the definitions array.
        entry: The raw JSON entry that failed validation.
        error: The validation error pydantic raised for it.

    Returns:
        A message naming the function (or its index, if it has no usable
        name) and every reason it was rejected. An unsupported parameter
        type is spelled out as such, e.g. "parameter 'm' has unsupported
        type 'array'".
    """
    name = entry.get("name") if isinstance(entry, dict) else None
    label = f"'{name}'" if isinstance(name, str) else f"at index {index}"

    reasons: list[str] = []

    for detail in error.errors():
        location = detail["loc"]
        is_parameter_type = (
            len(location) == 3
            and location[0] == "parameters"
            and location[2] == "type"
            and detail["type"] == "literal_error"
        )

        if is_parameter_type:
            reasons.append(
                f"parameter '{location[1]}' has unsupported type "
                f"{detail['input']!r}"
            )
        else:
            field = ".".join(str(part) for part in location) or "entry"
            reasons.append(f"{field}: {detail['msg']}")

    return f"skipping function {label}: " + "; ".join(reasons)


def load_function_definitions(path: str) -> list[FunctionDefinition]:
    """Load and validate function definitions from a JSON file.

    Args:
        path: Path to a JSON file containing an array of function
            definitions (see functions_definition.json in the spec).

    A definition that is invalid on its own (for example a parameter
    type the grammar cannot generate, such as "array", or a missing
    field) is skipped with a warning on stderr, so the other functions
    can still be used. Only a file with no usable definition at all is
    an error.

    Returns:
        The valid function definitions, in file order.

    Raises:
        InputFileError: If the file is missing, unreadable, not valid
            JSON, not a JSON array, or contains no valid definition.
    """
    file_path = Path(path)

    if not file_path.is_file():
        raise InputFileError(f"Function definitions file not found: {path}")

    try:
        with file_path.open("r", encoding="utf-8") as file:
            data = json.load(file)
    except (OSError, json.JSONDecodeError) as error:
        raise InputFileError(
            f"Could not read function definitions from {path}: {error}"
        ) from error

    if not isinstance(data, list):
        raise InputFileError(
            f"Function definitions file {path} must contain a JSON array."
        )

    functions: list[FunctionDefinition] = []

    for index, entry in enumerate(data):
        try:
            functions.append(FunctionDefinition.model_validate(entry))
        except ValidationError as error:
            warning = _describe_invalid_function(index, entry, error)
            print(f"Warning: {warning}", file=sys.stderr)

    if not data:
        raise InputFileError(f"Function definitions file {path} is empty.")

    if not functions:
        raise InputFileError(
            f"Function definitions file {path} has no valid function "
            f"definition ({len(data)} skipped, see the warnings above)."
        )

    return functions


def load_prompts(path: str) -> list[str]:
    """Load natural language prompts from a JSON test file.

    Args:
        path: Path to a JSON file containing an array of
            `{"prompt": "..."}` objects (see function_calling_tests.json).

    Returns:
        A list of natural language prompt strings, in file order.

    Raises:
        InputFileError: If the file is missing, unreadable, not valid
            JSON, or does not match the expected schema.
    """
    file_path = Path(path)

    if not file_path.is_file():
        raise InputFileError(f"Prompts file not found: {path}")

    try:
        with file_path.open("r", encoding="utf-8") as file:
            data = json.load(file)
    except (OSError, json.JSONDecodeError) as error:
        raise InputFileError(f"Could not read prompts from {path}: {error}") from error

    if not isinstance(data, list):
        raise InputFileError(f"Prompts file {path} must contain a JSON array.")

    prompts: list[str] = []

    for index, entry in enumerate(data):
        if not isinstance(entry, dict) or "prompt" not in entry:
            raise InputFileError(
                f"Entry at index {index} in {path} is missing a 'prompt' field."
            )
        prompts.append(str(entry["prompt"]))

    return prompts
