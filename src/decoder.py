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

# (can still grow, is complete) patterns for each value type. Numbers
# may start with one space because the tokenizer writes '": -2' as
# '":', ' -', '2'.
PATTERNS = {
    "string": (r'[^"\x00-\x1f]*', r'[^"\x00-\x1f]*'),
    "number": (r" ?-?(\d+(\.\d*)?)?", r" ?-?\d+(\.\d+)?"),
    "integer": (r" ?-?\d*", r" ?-?\d+"),
    "boolean": (r" ?(t|tr|tru|true|f|fa|fal|fals|false)?", r" ?(true|false)"),
}


def matches(pattern: str) -> Check:
    compiled = re.compile(pattern)
    return lambda text: compiled.fullmatch(text) is not None


def closing_at(token: str, ends: str) -> int:
    for index, char in enumerate(token):
        if char in ends:
            rest = token[index + 1:]
            return index if all(c in " ,}" for c in rest) else -1
    return -1


def build_prompt(functions: List[FunctionDefinition]) -> str:
    lines = [
        f"- {f.name}("
        + ", ".join(f"{k}: {v.type}" for k, v in f.parameters.items())
        + f") - {f.description}" for f in functions]
    system = ("You translate user requests into JSON function calls. "
              "Use one of these functions:\n" + "\n".join(lines) + "\n"
              "Take argument values from the request. Regex arguments "
              "are Python regular expressions. Answer with JSON only.")
    text = f"<|im_start|>system\n{system}<|im_end|>\n"
    for request, answer in EXAMPLES:
        text += f"<|im_start|>user\n{request}<|im_end|>\n"
        text += f"{ASSISTANT}{answer}<|im_end|>\n"
    return text


class Decoder(BaseModel):

    llm: Any
    tokens: List[str]

    @classmethod
    def load(cls, llm: Any) -> "Decoder":

        with open(llm.get_path_to_vocab_file(), encoding="utf-8") as file:
            size = len(json.load(file))
        texts = [str(llm.decode([i])) for i in range(size)]
        # Pieces of a multi-byte character decode to U+FFFD: skip them.
        return cls(llm=llm, tokens=["" if "�" in t else t
                                    for t in texts])

    def encode(self, text: str) -> List[int]:

        return [int(i) for i in self.llm.encode(text)[0].tolist()]

    def best(self, ids: List[int], choices: List[int]) -> int:

        if len(choices) == 1:
            return choices[0]
        logits = np.array(self.llm.get_logits_from_input_ids(ids))
        return choices[int(np.argmax(logits[choices]))]

    def generate(self, ids: List[int], grows: Check, done: Check,
                 ends: str) -> str:
        text = ""
        for _ in range(MAX_TOKENS):
            grow = [i for i, t in enumerate(self.tokens)
                    if t and grows(text + t)]
            stop = {i: k for i, t in enumerate(self.tokens)
                    if (k := closing_at(t, ends)) >= 0
                    and done(text + t[:k])}
            if not grow and not stop:
                break
            choice = self.best(ids, grow + list(stop))
            if choice in stop:
                return text + self.tokens[choice][:stop[choice]]
            ids.append(choice)
            text += self.tokens[choice]
        return text

    def value(self, ids: List[int], kind: str) -> Value:
        grows, done = PATTERNS[kind]
        ends = '"' if kind == "string" else ",}"
        text = self.generate(ids, matches(grows), matches(done), ends)
        try:
            if kind == "number":
                return float(text)
            if kind == "integer":
                return int(text)
        except ValueError:  # cut off by MAX_TOKENS
            return 0.0 if kind == "number" else 0
        return text.strip() == "true" if kind == "boolean" else text

    def call(self, header: List[int], prompt: str,
             functions: List[FunctionDefinition]) -> FunctionCall:

        ids = header + self.encode(f"<|im_start|>user\n{prompt}<|im_end|>\n"
                                   f'{ASSISTANT}{{"name": "')
        by_name = {f.name: f for f in functions}
        name = self.generate(
            ids, lambda s: any(n.startswith(s) for n in by_name),
            lambda s: s in by_name, '"')
        ids += self.encode('", "parameters": {')
        arguments: Dict[str, Value] = {}
        for i, (key, spec) in enumerate(by_name[name].parameters.items()):
            comma = ", " if i else ""
            quote = ' "' if spec.type == "string" else ""
            ids += self.encode(f"{comma}{json.dumps(key)}:{quote}")
            arguments[key] = self.value(ids, spec.type)
        return FunctionCall(prompt=prompt, name=name, parameters=arguments)
