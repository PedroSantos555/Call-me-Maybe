import json
import re
from typing import Any, Callable, Dict, List

import numpy as np
from pydantic import BaseModel

from src.models import FunctionCall, FunctionDefinition, Value

Check = Callable[[str], bool]

MAX_TOKENS = 100
ASSISTANT = "<|im_start|>assistant\n<think>\n\n</think>\n\n"
EXAMPLES = [
    ("Replace each comma in 'a,b,c' with a semicolon",
     '{"name": "fn_regex_replace", "parameters": '
     '{"text": "a,b,c", "pattern": ",", "with": ";"}}'),
    ("Multiply -3 by 2.5",
     '{"name": "fn_multiply", "parameters": {"x": -3.0, "y": 2.5}}'),
]

# valid json char. Useful for dealing with pesky backslash situations
CHAR = (r'(?:[^"\\\x00-\x1f]|\\["\\/bfnrt]|\\u[0-9a-fA-F]{4})')

# (can still grow, is complete) patterns for each value type. Numbers
# may start with one space because the tokenizer writes '": -2' as
# '":', ' -', '2'.

PATTERNS = {
    "string": (r' ?(?:"' + CHAR + r'*(?:\\(?:u[0-9a-fA-F]{0,3})?)?)?',
               r' ?"' + CHAR + r'*'),
    # number

    "number": (r" ?-?(\d+(\.\d*)?)?", r" ?-?\d+(\.\d+)?"),
    "integer": (r" ?-?\d*", r" ?-?\d+"),
    "boolean": (r" ?(t|tr|tru|true|f|fa|fal|fals|false)?", r" ?(true|false)"),
}


def matches(pattern: str) -> Check:
    """Simple func that checks wether completed text matches
    appropriate regex pattern"""

    compiled = re.compile(pattern)
    return lambda text: compiled.fullmatch(text) is not None


def closing_at(token: str, ends: str) -> int:
    """Checks when in a token a string/boolean etc end,
    to prevent messes with chunky tokens like '},'

    Returns -1 if there's no end and the index of any ending it finds"""

    for index, char in enumerate(token):

        if char in ends:
            rest = token[index + 1:]
            return index if all(c in " ,}" for c in rest) else -1
    return -1


def build_prompt(functions: List[FunctionDefinition]) -> str:
    """Creates the prompt that the LLM reads.
    Gives it instructions and some random examples of successful prompts"""

    lines = [
        f"- {f.name}("
        + ", ".join(f"{k}: {v.type}" for k, v in f.parameters.items())
        + f") - {f.description}" for f in functions]

    system = ("Translate user requests into JSON function calls. "
              "Use one of these functions:\n" + "\n".join(lines) + "\n"
              "Take argument values from the request. Regex arguments "
              "are Python regular expressions. Answer with JSON only.")

    text = f"<|im_start|>system\n{system}<|im_end|>\n"

    for request, answer in EXAMPLES:
        text += f"<|im_start|>user\n{request}<|im_end|>\n"
        text += f"{ASSISTANT}{answer}<|im_end|>\n"

    return text


class Decoder(BaseModel):
    """Creates valid JSON outputs that match the expected syntax
    and make sense!

    Attributes:
        llm: the Qwen small llm model from sdk
        tokens: string list/version of every token the model uses"""

    llm: Any
    tokens: List[str]

    @classmethod
    def load(cls, llm: Any) -> "Decoder":
        """Creates decoder and decodes the full vocab"""

        with open(llm.get_path_to_vocab_file(), encoding="utf-8") as file:
            size = len(json.load(file))

        texts = [str(llm.decode([i])) for i in range(size)]

        # best ignore some trash characters from multi char tokens
        return cls(llm=llm, tokens=["" if "�" in t else t
                                    for t in texts])

    def encode(self, text: str) -> List[int]:
        "Encodes text into the corresponding token ids"

        return [int(i) for i in self.llm.encode(text)[0].tolist()]

    def best(self, ids: List[int], choices: List[int]) -> int:
        """Choose the highest value logit (if there are multiple choices)"""

        if len(choices) == 1:  # this saves a lot of time!
            return choices[0]

        logits = np.array(self.llm.get_logits_from_input_ids(ids))

        return choices[int(np.argmax(logits[choices]))]  # greedy

    def generate(self, ids: List[int], grows: Check, done: Check,
                 ends: str) -> str:
        """Core of constraining.
        Creates valid value of a specific type and converts it to str

        Does this by matching possible combinations with the regex patterns
        for different kinds of data. For the sake of efficiency
        no logit is set to -inf. Invalid combinations are simply ignored

        Arguments:

            ids: prexisting output tokens for this answer

            grows: Checks if answer can "grow" into a valid answer,
                and lists the tokens that allow that to happen

            done: Checks if there's a valid complete answer,
                lists valid end tokens,
                and the index of their (valid) closing character

            ends: closing character"""

        text = ""

        for _ in range(MAX_TOKENS):

            # Checks if existing text + a given token fits valid pattern
            grow = [i for i, t in enumerate(self.tokens)
                    if t and grows(text + t)]

            # or is valid finish (this is a dict)
            stop = {i: k for i, t in enumerate(self.tokens)
                    if (k := closing_at(t, ends)) >= 0
                    and done(text + t[:k])}

            if not grow and not stop:  # no valid pattern
                break

            choice = self.best(ids, grow + list(stop))

            if choice in stop:  # final token found
                return text + self.tokens[choice][:stop[choice]]

            ids.append(choice)
            text += self.tokens[choice]

        return text

    def value(self, ids: List[int], kind: str) -> Value:
        """Creates value of a specific kind"""

        grows, done = PATTERNS[kind]
        ends = '"' if kind == "string" else ",}"
        text = self.generate(ids, matches(grows), matches(done), ends)

        try:
            if kind == "number":
                return float(text)
            if kind == "integer":
                return int(text)

        except ValueError:  # too few MAX_TOKENS
            return 0.0 if kind == "number" else 0

        if kind == "boolean":
            return text.strip() == "true"

        # string gen that gets rid of trailing whitespace
        # and handles JSON style backspaces
        try:
            return str(json.loads(text.strip() + '"'))
        except ValueError:
            return text.strip().lstrip('"')

    def call(self, header: List[int], prompt: str,
             functions: List[FunctionDefinition]) -> FunctionCall:
        """Generates the "Function call" - the class that stores
        the final information for the structured output

        A lot of the JSON syntax is added automatically without the LLM,
        which is reserved for function names and some arguments

        Arguments:
            header:

            prompt: the user prompt

            functions: list of callable functions
            """

        ids = header + self.encode(f"<|im_start|>user\n{prompt}<|im_end|>\n"
                                   f'{ASSISTANT}{{"name": "')

# This method uses a lot of Qwen3 specific syntax to essentially guide
# its thought process. Start, end, think and the " assistant" are
# single tokens that tell the model what to read and when to "think",
# which allows me to save tokens and time

        by_name = {f.name: f for f in functions}

        name = self.generate(
            ids, lambda s: any(n.startswith(s) for n in by_name),
            lambda s: s in by_name, '"')

        ids += self.encode('", "parameters": {')
        arguments: Dict[str, Value] = {}

        for i, (key, spec) in enumerate(by_name[name].parameters.items()):
            comma = ", " if i else ""
            ids += self.encode(f"{comma}{json.dumps(key)}:")
            arguments[key] = self.value(ids, spec.type)

        return FunctionCall(prompt=prompt, name=name, parameters=arguments)
