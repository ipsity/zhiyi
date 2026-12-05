"""Conservative defaults and optional model capabilities for desktop translation."""

import os
import re
from dataclasses import dataclass
from urllib.parse import urlsplit


def optional_limit(name: str) -> int | None:
    value = os.environ.get(name)
    if not value:
        return None
    if not value.isascii() or not value.isdecimal() or not 0 < int(value) <= 10**9:
        raise ValueError(f"{name} 必须是正整数。")
    return int(value)


@dataclass(frozen=True)
class ModelBudget:
    context_tokens: int
    output_tokens: int
    tokenizer: str

    @classmethod
    def for_endpoint(cls, base_url: str, model: str):
        context, output, tokenizer = 4096, 3072, "conservative"
        if urlsplit(base_url).hostname == "api.openai.com":
            if model == "gpt-4o-mini" or model.startswith("gpt-4o-mini-"):
                context, output, tokenizer = 128000, 16384, "o200k_base"
            elif model == "gpt-4o" or model.startswith("gpt-4o-"):
                # The earliest dated GPT-4o snapshot had a smaller output cap.
                context, output, tokenizer = 128000, 4096, "o200k_base"
        context = optional_limit("ZHIYI_MODEL_CONTEXT_TOKENS") or context
        output = optional_limit("ZHIYI_MODEL_MAX_OUTPUT_TOKENS") or min(
            output, context - 512
        )
        tokenizer = os.environ.get("ZHIYI_MODEL_TOKENIZER", tokenizer)
        if context < 1024 or not 256 <= output < context:
            raise ValueError(
                "模型上下文至少 1024 Token，输出上限须在 256 与上下文上限之间。"
            )
        if tokenizer not in {"conservative", "o200k_base", "cl100k_base"}:
            raise ValueError(
                "ZHIYI_MODEL_TOKENIZER 须为 conservative、o200k_base 或 cl100k_base。"
            )
        return cls(context, output, tokenizer)

    def batch_policy(self):
        return {
            "version": 4,
            "limits": (self.context_tokens, self.context_tokens, self.context_tokens),
            "output_tokens": self.output_tokens,
            "tokenizer": self.tokenizer,
        }


def estimate_tokens(text: str) -> int:
    ascii_chars = sum(char.isascii() for char in text)
    return (ascii_chars + 2) // 3 + len(text) - ascii_chars


SINGLE_INPUT = "\n\nNow translate the following text:\n\n"
_TEXT_UNITS = re.compile(
    r"<!--.*?-->|<[^>\n]+>|\{[^{}\n]+\}|\[\[.*?\]\]|%%.*?%%|%[sd]|[^\s<\[\{%]+|\s+|.",
    re.DOTALL,
)


def split_single_prompt(prompt: str, budget: ModelBudget, *, max_input=None):
    """Split only at text boundaries outside paired markup, retaining all whitespace."""
    prefix, separator, text = prompt.partition(SINGLE_INPUT)
    if not separator:
        return [prompt]
    framing = prefix + separator
    available = budget.context_tokens - estimate_tokens(framing) - 96
    limit = min((available - 64) // 3, (budget.output_tokens - 64) // 2)
    if max_input is not None:
        limit = min(limit, max_input)
    if limit < 1:
        raise ValueError("翻译提示词已用尽模型上下文预算")
    if estimate_tokens(text) <= limit:
        return [prompt]
    chunks = []
    start = last = sentence = 0
    depth = 0
    tokens = 0
    tokens_at_sentence = 0
    for match in _TEXT_UNITS.finditer(text):
        unit = match[0]
        if unit.startswith("</"):
            depth = max(0, depth - 1)
        elif re.fullmatch(r"<[A-Za-z][^>]*?(?<!/)>", unit):
            depth += 1
        tokens += estimate_tokens(unit)
        if tokens > limit:
            if last <= start:
                raise ValueError("单个公式、标记段或连续文本超出模型预算，无法安全拆分")
            end = (
                sentence
                if sentence > start and tokens_at_sentence >= limit // 2
                else last
            )
            chunks.append(framing + text[start:end])
            start = end
            tokens = estimate_tokens(text[start : match.end()])
            if tokens > limit:
                raise ValueError("单个公式、标记段或连续文本超出模型预算，无法安全拆分")
        if depth == 0:
            last = match.end()
            if (
                unit.rstrip().endswith((".", "?", "!", "。", "？", "！"))
                or "\n" in unit
            ):
                sentence = last
                tokens_at_sentence = tokens
    chunks.append(framing + text[start:])
    return chunks
