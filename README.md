*This project has been created as part of the 42 curriculum by pcoelho-.*

# call me maybe

## Description

**call me maybe** turns natural-language requests into function calls using a small language model (Qwen3-0.6B). Given *"What is the sum of 2 and 3?"*, it does not answer 5. It outputs which function to call and with what arguments:

```json
{"prompt": "What is the sum of 2 and 3?", "name": "fn_add_numbers", "parameters": {"a": 2.0, "b": 3.0}}
```

A 0.6B model asked to write JSON often fails: it adds prose, invents function names, or uses the wrong types. This project uses **constrained decoding** instead, which steers generation token by token so that the output is always valid JSON matching the function definitions.

| File | Role |
|---|---|
| `src/__main__.py` | Command line, loading and validating the inputs, writing the output, error handling |
| `src/models.py` | Pydantic models for the input and output files |
| `src/decoder.py` | The prompt and the constrained decoder |
| `llm_sdk/` | The provided SDK (unchanged) |

## Instructions

Requirements: Python 3.10 or later and [uv](https://docs.astral.sh/uv/). The Qwen3-0.6B model (about 1.5 GB) is downloaded on the first run.

```
make install        # uv sync
make run            # uv run python -m src
make debug          # run under pdb
make lint           # flake8 + mypy with the subject's flags
make lint-strict    # flake8 + mypy --strict
make clean          # remove caches
make fclean         # also remove .venv and data/output
```

Custom files (these are the defaults):
```
uv run python -m src --functions_definition data/input/functions_definition.json \
    --input data/input/function_calling_tests.json --output data/output/function_calls.json
```

## Algorithm

The model writes one **token** at a time. At each step it returns a **logit** (score) for each of its ~150,000 tokens, and the best token is appended.

**Constraining:** at each step, only the tokens that keep the output valid are considered, and the best of those is picked. This is equivalent to setting every other logit to minus infinity. The model still makes every choice, but only among valid options.

**The program writes the fixed parts itself.** Braces, quotes, `"name"`, `"parameters"` and the parameter keys are appended directly as tokens. The model is only asked for the function name and the values:

```
{"name": "fn_add_numbers", "parameters": {"a": 2.0, "b": 3.0}}
 └─fixed─┘ └──choice────┘ └─────fixed─────┘ └c┘  └fixed┘ └c┘
```

**One generic loop** (`Decoder.generate`) produces every value. A value type is described by two checks and its closing characters:

| Value | "can still grow" | "is complete" | closed by |
|---|---|---|---|
| function name | is a prefix of a defined name | is a defined name | `"` |
| `string` | no `"` and no control characters | same | `"` |
| `number` | `" ?-?(\d+(\.\d*)?)?"` | `" ?-?\d+(\.\d+)?"` | `,` or `}` |
| `integer` | `" ?-?\d*"` | `" ?-?\d+"` | `,` or `}` |
| `boolean` | a prefix of `true` / `false` | `true` or `false` | `,` or `}` |

At each step a token is allowed if:
- the text plus the token can still grow into a valid value, or
- the token closes a complete value: it contains the closing character, followed only by `,`, `}` or spaces. The model naturally writes merged closing tokens like `",` or `}}`.

If only one token is allowed, the model is not called at all. The text of every token is known because the program reads the vocabulary file (`get_path_to_vocab_file()`) and decodes each token once at startup.

Finally the values are converted (`float`, `int`, `bool`), checked by the pydantic `FunctionCall` model and written with `json.dump`, so the output file is always valid JSON.

## Design decisions

- **Simplicity over speed.** Allowed tokens are found by scanning the whole vocabulary in plain Python at each step (about 0.1–0.3 s per step), instead of precomputed numpy masks. The code is much shorter, but slower.
- **The function is chosen by the model**, through its logits limited to the defined names. There are no keyword rules.
- **Greedy decoding** (always the best allowed token) makes the output deterministic.
- **Numbers may start with one space.** Qwen writes `": -2` as `":`, ` -`, `2`, so the forced key text stops at `:`. Without this, the model never produced negative numbers.
- **Backslashes in strings are kept as written**, so a regex like `\d+` stays `\d+`. As a consequence, a string value cannot contain `"`.
- **Chat-format prompt with two examples** that use made-up functions. They show the answer format and negative and decimal numbers, without revealing answers for the real functions.
- **Every value is limited to 100 tokens**, so generation always stops.

## Performance

On the 11 provided prompts:

| | Result |
|---|---|
| Function choice | 11/11 correct |
| Fully correct arguments | 10/11 (the "asterisks" replacement came out as `" *"`) |
| Valid JSON | 100%, by construction |

The SDK recomputes the whole sequence on every call, so time grows with the number of model calls × prompt length, plus the vocabulary scans. On a GTX 1070, 23 test prompts took about 110 s. On a CPU it is several times slower.

## Challenges

- **Negative numbers disappeared** (`-2.25` became `2.25`): a forced space token kept the model from writing ` -`. Fixed by letting numbers start with a space.
- **Values ran until the token limit** (`foo|bar|bar|…`) when only an exact `"` could close a string, because the model wants to close with merged tokens like `",`. Fixed by accepting a closing character followed by `,`, `}` or spaces.
- **Prompt choice:** plain and chat formats, with different examples, were compared on the provided prompts plus 12 extra ones. The chat format with two examples was the most accurate.

## Testing strategy

- The provided prompts, plus extra prompts with negative and decimal numbers, apostrophes, commas and punctuation in strings, and different phrasings.
- A custom function file with `integer`, `boolean`, multi-parameter and zero-parameter functions.
- Error cases: missing file, invalid JSON, a missing `prompt` key, an unsupported parameter type, and an empty function list. Each prints `Error: ...` and exits with code 1.
- The output file is parsed again with `json.load`.
- `make lint` and `make lint-strict` pass.

**Known limitations:** the small model sometimes picks a well-formed but wrong value (`" *"` for "asterisks", `" "` for "remove all spaces"); an empty prompt still produces a call; string values cannot contain `"`; only `number`, `integer`, `string` and `boolean` parameters are supported.

## Example usage

```
$ make run
[1/11] 'What is the sum of 2 and 3?' -> fn_add_numbers {"a": 2.0, "b": 3.0}
[3/11] 'Greet shrek' -> fn_greet {"name": "shrek"}
...
Wrote 11 call(s) to data/output/function_calls.json

$ uv run python -m src --input missing.json
Error: [Errno 2] No such file or directory: 'missing.json'
```

## Resources

- Qwen3 model card: https://huggingface.co/Qwen/Qwen3-0.6B
- Hugging Face, "Generation strategies": https://huggingface.co/docs/transformers/generation_strategies
- Willard & Louf, *Efficient Guided Generation for Large Language Models* (2023): https://arxiv.org/abs/2307.09702
- JSON specification: https://www.json.org
- Pydantic documentation: https://docs.pydantic.dev
- uv documentation: https://docs.astral.sh/uv/

### Use of AI
AI (Claude) was used to explain constrained decoding and the subject. It also wrote the implementation (all files in `src/`), the configuration files and this README, and ran the experiments and tests described above. The code was then reviewed to be able to explain and modify every part of it.
