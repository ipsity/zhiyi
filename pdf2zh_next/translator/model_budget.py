"""Conservative defaults and optional model capabilities for desktop translation."""

import json
import os
import re
from dataclasses import dataclass
from os.path import commonprefix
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
_REPAIR_HEADER = "\n\n## Output for this repair\n"
_REPAIR_INPUT = "\n\n## Here is the input:\n\n"
_REPAIR_REPLY_RULE = (
    'Return a JSON array of objects with numeric "id" and translated string "output".'
)
_PLACEHOLDER_MARKUP = re.compile(r"(\{v[0-9]+\}|<style id='[0-9]+'>|</style>)")
_UNEXPECTED_PLACEHOLDER = re.compile(r"\{\s*v\s*[0-9]+\s*\}|<\s*/?\s*style\b", re.I)
_TEXT_UNITS = re.compile(
    r"<!--.*?-->|<[^>\n]+>|\{[^{}\n]+\}|\[\[.*?\]\]|%%.*?%%|%[sd]|[^\s<\[\{%]+|\s+|.",
    re.DOTALL,
)


def compact_protected_reply_prompt(prompt: str, *, json_mode: bool) -> str:
    """Shorten the response envelope for a group of protected repairs."""
    prefix, marker, items = prompt.rpartition(_REPAIR_INPUT)
    head, section, output = prefix.rpartition(_REPAIR_HEADER)
    if not marker or not section or _REPAIR_REPLY_RULE not in output:
        return prompt
    example = '[[0,"你好"]]'
    rule = 'Return only a JSON array of pairs of the form [id, "translated text"].'
    if json_mode:
        example = '{"translations":' + example + "}"
        rule = 'Return only a JSON object with a "translations" array of [id, "translated text"] pairs.'

    return (
        head
        + section
        + output.replace(_REPAIR_REPLY_RULE, f"{rule} Example: {example}.", 1)
        + marker
        + items
    )


def protected_repair(
    prompt: str, budget: ModelBudget | None
) -> tuple[str, int, list[str]] | None:
    """Build one request for the translatable spans, keeping markup in a local layout."""
    prefix, separator, source = prompt.partition(SINGLE_INPUT)
    if not separator or budget is None:
        return None
    layout = _PLACEHOLDER_MARKUP.split(source)
    if len(layout) == 1:
        return None
    spans = [
        {"id": index, "input": part.strip()}
        for index, part in enumerate(layout)
        if index % 2 == 0 and any(char.isalpha() for char in part)
    ]
    if not spans:
        return None
    prefix = prefix.rsplit("\n## Output\n", 1)[0]
    request = (
        f"{prefix}{_REPAIR_HEADER}"
        "The numbered entries are consecutive text spans of one paragraph. "
        "A gap between IDs marks a locally preserved formula or style boundary. "
        "Use the surrounding entries as context, and keep each entry's meaning in its own output. "
        + _REPAIR_REPLY_RULE
        + " Return each ID exactly once. Do not add formulas, tags, or Markdown."
        + _REPAIR_INPUT
        + json.dumps(spans, ensure_ascii=False, separators=(",", ":"))
    )
    output = _repair_output_budget(request, spans, budget)
    return (request, output, layout) if output is not None else None


def _repair_output_budget(request, spans, budget):
    reserve = max(
        256,
        2 * sum(estimate_tokens(row["input"]) for row in spans) + 16 * len(spans) + 64,
    )
    available = min(
        budget.output_tokens, budget.context_tokens - estimate_tokens(request) - 96
    )
    if available < reserve:
        return None
    return min(available, reserve + reserve // 2)


def protected_repair_batch(prompts, budget: ModelBudget | None):
    """Pack ready repairs, sharing instructions and preserving each paragraph's context."""
    if budget is None or len(prompts) < 2:
        return None
    prefixes, spans = [], []
    best = None
    for paragraph, prompt in enumerate(prompts):
        framing, _, items = prompt.rpartition(_REPAIR_INPUT)
        prefix, _, _ = framing.rpartition(_REPAIR_HEADER)
        prefixes.append(prefix)
        for row in json.loads(items):
            spans.append(
                {
                    "id": len(spans),
                    "paragraph": paragraph,
                    "span": row["id"],
                    "input": row["input"],
                }
            )
        if paragraph == 0:
            continue

        shared = commonprefix(prefixes)
        if any(prefix != shared for prefix in prefixes):
            shared = shared.rpartition("\n")[0]
        contexts = {
            index: prefix[len(shared) :].strip()
            for index, prefix in enumerate(prefixes)
            if prefix[len(shared) :].strip()
        }
        context_block = (
            "\n\nAdditional context by paragraph number:\n"
            + json.dumps(contexts, ensure_ascii=False, separators=(",", ":"))
            if contexts
            else ""
        )
        request = (
            f"{shared}{context_block}{_REPAIR_HEADER}"
            "Each paragraph contains consecutive text spans ordered by span number. "
            "A gap marks a locally preserved formula or style boundary. Use context "
            "from the same paragraph and keep each span's meaning in its own output. "
            + _REPAIR_REPLY_RULE
            + " Return each ID exactly once. Do not add formulas, tags, or Markdown."
            + _REPAIR_INPUT
            + json.dumps(spans, ensure_ascii=False, separators=(",", ":"))
        )
        output = _repair_output_budget(request, spans, budget)
        if output is None:
            break
        best = paragraph + 1, request, output
    return best


def restore_protected_repair(layout: list[str], rows: list[dict]) -> str:
    """Restore markup after batch_reply has matched responses to the requested IDs."""
    restored = layout.copy()
    for row in rows:
        output = row["output"]
        if output is None or _UNEXPECTED_PLACEHOLDER.search(output):
            return ""
        index = row["id"]
        source = layout[index]
        restored[index] = (
            source[: len(source) - len(source.lstrip())]
            + output.strip()
            + source[len(source.rstrip()) :]
        )
    return "".join(restored)


def restore_protected_batch(prompt, layouts, rows):
    expected = json.loads(prompt.rsplit(_REPAIR_INPUT, 1)[1])
    parts = [[] for _ in layouts]
    for item, row in zip(expected, rows, strict=True):
        parts[item["paragraph"]].append({"id": item["span"], "output": row["output"]})
    return [
        restore_protected_repair(layout, result) or None
        for layout, result in zip(layouts, parts, strict=True)
    ]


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
