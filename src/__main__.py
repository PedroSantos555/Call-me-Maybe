"""Entry point: ``uv run python -m src``."""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, List

from pydantic import TypeAdapter

from src.decoder import Decoder, build_prompt
from src.models import FunctionCall, FunctionDefinition, PromptItem


def load(path: str, schema: Any) -> Any:
    """Read a JSON file and validate it against schema.

    Raises the following error:
        OSError: If the file cannot be read.
        ValueError: If it is not valid JSON or does not match the schema.
    """

    with open(path, encoding="utf-8-sig") as file:
        try:
            return TypeAdapter(schema).validate_python(json.load(file))

        except ValueError as exc:
            raise ValueError(f"{path}: {exc}") from None


def run(args: argparse.Namespace) -> None:
    """Load the inputs, generate every call and write the output file."""

    functions: List[FunctionDefinition] = load(
        args.functions_definition, List[FunctionDefinition])

    prompts: List[PromptItem] = load(args.input, List[PromptItem])

    if not functions:
        raise ValueError("the function definition file is empty")

    from llm_sdk import Small_LLM_Model
    decoder = Decoder.load(Small_LLM_Model())
    header = decoder.encode(build_prompt(functions))
    calls: List[FunctionCall] = []

    for number, item in enumerate(prompts, 1):
        try:
            call = decoder.call(header, item.prompt, functions)
        except Exception as exc:
            print(f"Error: prompt {number} skipped: {exc}", file=sys.stderr)
            continue
        calls.append(call)
        print(f"[{number}/{len(prompts)}] {item.prompt!r} -> {call.name} "
              f"{json.dumps(call.parameters)}", flush=True)

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)

    with open(args.output, "w", encoding="utf-8") as file:
        json.dump([c.model_dump() for c in calls], file, indent=2)

    print(f"Wrote {len(calls)} call(s) to {args.output}")


def main() -> None:
    """Parse the arguments and run, turning every failure into a message."""

    parser = argparse.ArgumentParser(description="Function calling.")

    parser.add_argument("--functions_definition",
                        default="data/input/functions_definition.json")
    parser.add_argument("--input",
                        default="data/input/function_calling_tests.json")
    parser.add_argument("--output",
                        default="data/output/function_calls.json")
    try:
        run(parser.parse_args())
    except KeyboardInterrupt:
        sys.exit("Error: interrupted")
    except Exception as exc:
        sys.exit(f"Error: {exc}")


if __name__ == "__main__":
    main()
