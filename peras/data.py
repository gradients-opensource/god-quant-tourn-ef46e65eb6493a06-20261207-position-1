"""Row formatting and tokenisation as the validator does it, the calibration file, and padded batching."""

from __future__ import annotations

import json
import logging
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Iterator

import torch

if TYPE_CHECKING:
    from peras.contract import Task

logger = logging.getLogger("peras")

IGNORE_INDEX = -100
MAX_LEN_CAP = 4096
SENTINEL = "⁣GODSENTINEL⁣"
TOKENIZER_DEFAULT = "tokenizer_default"
FALLBACK_PREFIX = "tokenizer_default_fallback_"
CHATML_TEMPLATE = (
    "{% for message in messages %}"
    "{{ '<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>' + '\n' }}"
    "{% endfor %}"
    "{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"
)
_TOKENISE_CHUNK = 512


@dataclass
class Example:
    """One tokenised row: labels[t] is input_ids[t] where supervised and -100 elsewhere."""

    input_ids: list[int]
    labels: list[int]
    reference_loss: float | None = None


def _clean_loss(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    return float(value)


def load_calibration(path: Path | None) -> tuple[list[Example], float | None]:
    """Read the calibration file: its examples with their reference losses and the top-level reference loss.

    A missing or unreadable file yields ([], None); malformed examples are skipped.
    """
    if path is None or not Path(path).is_file():
        return [], None
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        raw_examples = payload["examples"]
        if not isinstance(raw_examples, list):
            raise TypeError(f"examples is a {type(raw_examples).__name__}, not a list")
    except (OSError, ValueError, KeyError, TypeError) as error:
        logger.warning("calibration file %s is unreadable: %s", path, error)
        return [], None
    examples = []
    for raw in raw_examples:
        try:
            ids = [int(t) for t in raw["input_ids"]]
            labels = [int(t) for t in raw["labels"]]
        except (KeyError, TypeError, ValueError, IndexError, OverflowError):
            logger.warning("skipping a malformed calibration example")
            continue
        if not ids or len(ids) != len(labels):
            logger.warning("skipping a calibration example with mismatched lengths")
            continue
        examples.append(Example(ids, labels, _clean_loss(raw.get("reference_loss"))))
    return examples, _clean_loss(payload.get("reference_loss") if isinstance(payload, dict) else None)


def max_length_for(config: dict) -> int:
    """The longest example kept: min(4096, max_position_embeddings - 1), 4096 when the config does not say."""
    context = config.get("max_position_embeddings")
    if not isinstance(context, int):
        text_config = config.get("text_config")
        context = text_config.get("max_position_embeddings") if isinstance(text_config, dict) else None
    if not isinstance(context, int) or isinstance(context, bool):
        return MAX_LEN_CAP
    return min(MAX_LEN_CAP, context - 1)


def _text(value: object) -> str:
    return "" if value is None else str(value)


def instruct_prompt_and_completion(row: dict, dataset_type: dict) -> tuple[str, str] | None:
    """The prompt and completion strings of an instruct row; None when the completion is empty."""
    f_instruction = dataset_type.get("field_instruction") or "instruction"
    f_input = dataset_type.get("field_input") or "input"
    f_output = dataset_type.get("field_output") or "output"
    f_system = dataset_type.get("field_system") or "system"
    completion = _text(row.get(f_output))
    if not completion:
        return None
    instruction, input_text = _text(row.get(f_instruction)), _text(row.get(f_input))
    if input_text:
        default_format = "{instruction} {input}" if dataset_type.get("field_input") else "{instruction}"
        turn_format = dataset_type.get("format") or default_format
    else:
        turn_format = dataset_type.get("no_input_format") or "{instruction}"
    system = _text(row[f_system]) if f_system in row else _text(dataset_type.get("system_prompt"))
    system_format = dataset_type.get("system_format", "{system}")
    prefix = system_format.format(system=system) if system and system_format else ""
    return prefix + turn_format.format(instruction=instruction, input=input_text), completion


def _encode_batch(tokenizer, texts: list[str]) -> list[list[int] | None]:
    """Token ids with the tokenizer's default special tokens, identical to encoding each text on its own.

    A chunk the tokenizer rejects (for example a lone surrogate in one text) is encoded text by text, and a text that
    still fails gets None, so one bad row cannot discard its neighbours."""
    ids: list[list[int] | None] = []
    for start in range(0, len(texts), _TOKENISE_CHUNK):
        chunk = texts[start : start + _TOKENISE_CHUNK]
        try:
            ids.extend(tokenizer(chunk, add_special_tokens=True)["input_ids"])
        except Exception:  # noqa: BLE001 - the tokenizer raises TypeError, ValueError or its own exceptions
            ids.extend(_encode_each(tokenizer, chunk))
    return ids


def _encode_each(tokenizer, texts: list[str]) -> list[list[int] | None]:
    out: list[list[int] | None] = []
    for text in texts:
        try:
            out.append(list(tokenizer(text, add_special_tokens=True)["input_ids"]))
        except Exception:  # noqa: BLE001 - see _encode_batch
            logger.warning("dropping a row the tokenizer cannot encode")
            out.append(None)
    return out


def _instruct_examples(rows: list[dict], dataset_type: dict, tokenizer) -> list[Example | None]:
    """One entry per row: the example, or None for a row that has nothing to supervise or cannot be formatted."""
    pairs: list[tuple[str, str] | None] = []
    for row in rows:
        try:
            pairs.append(instruct_prompt_and_completion(row, dataset_type))
        except (KeyError, IndexError, ValueError, AttributeError):
            pairs.append(None)
    live = [i for i, pair in enumerate(pairs) if pair is not None]
    prompt_ids = dict(zip(live, _encode_batch_nonempty(tokenizer, [pairs[i][0] for i in live])))
    completion_ids = _encode_batch(tokenizer, [pairs[i][1] for i in live])
    bos, eos = tokenizer.bos_token_id, tokenizer.eos_token_id
    out: list[Example | None] = [None] * len(rows)
    for i, completion in zip(live, completion_ids):
        if completion is None or prompt_ids[i] is None:
            continue
        completion = list(completion)
        if completion and completion[0] == bos:
            completion = completion[1:]
        if eos is not None and (not completion or completion[-1] != eos):
            completion.append(eos)
        prompt = prompt_ids[i]
        out[i] = Example(prompt + completion, [IGNORE_INDEX] * len(prompt) + completion)
    return out


def _encode_batch_nonempty(tokenizer, prompts: list[str]) -> list[list[int] | None]:
    """Prompt ids; an empty prompt gets no ids at all, not even a BOS; None where the tokenizer fails."""
    slots = [i for i, p in enumerate(prompts) if p]
    encoded = dict(zip(slots, _encode_batch(tokenizer, [prompts[i] for i in slots])))
    ids = [encoded.get(i, []) for i in range(len(prompts))]
    return [None if row is None else list(row) for row in ids]


def resolve_chat_template(name: str | None, tokenizer) -> str:
    """The jinja template a chat_template name selects; unknown names fall back to the tokenizer's, then ChatML."""
    own = getattr(tokenizer, "chat_template", None)
    if isinstance(own, dict):
        own = own.get("default")
    choice = name or TOKENIZER_DEFAULT
    if choice == TOKENIZER_DEFAULT or choice.startswith(FALLBACK_PREFIX):
        if own:
            return own
    elif choice != "chatml":
        logger.warning("unknown chat template name %r, using the tokenizer's template", choice)
        if own:
            return own
    return CHATML_TEMPLATE


@dataclass
class _Message:
    role: str
    content: str | None

    def as_dict(self) -> dict[str, str]:
        return {"role": self.role} if self.content is None else {"role": self.role, "content": self.content}


def _coerce_text(value: object) -> str | None:
    if value is None or isinstance(value, str):
        return value
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return str(value)
    raise ValueError("message content must be text")


def chat_messages(row: dict, dataset_type: dict) -> list[_Message]:
    """The row's conversation with roles mapped to user and assistant; raises ValueError on a malformed row."""
    column = dataset_type.get("chat_column") or "conversations"
    role_field = dataset_type.get("chat_role_field") or "role"
    content_field = dataset_type.get("chat_content_field") or "content"
    role_map = {}
    if dataset_type.get("chat_assistant_reference") is not None:
        role_map[dataset_type["chat_assistant_reference"]] = "assistant"
    if dataset_type.get("chat_user_reference") is not None:
        role_map[dataset_type["chat_user_reference"]] = "user"
    raw = row.get(column)
    if isinstance(raw, str):
        raw = json.loads(raw)
    if not isinstance(raw, list):
        raise ValueError("chat column must be a list of messages")
    messages = []
    for message in raw:
        if not isinstance(message, dict) or message.get(role_field) is None:
            raise ValueError("malformed chat message")
        role = message[role_field]
        role = role_map.get(role, role) if isinstance(role, (str, int, float)) else None
        if role is None:
            raise ValueError("malformed chat role")
        messages.append(_Message(str(role), _coerce_text(message.get(content_field))))
    return messages


class _ChatRenderer:
    """Renders conversations with a fixed template and tokenises them with character offsets."""

    def __init__(self, tokenizer, template: str):
        if not getattr(tokenizer, "is_fast", False):
            raise TypeError("chat labelling needs a fast tokenizer")
        self.tokenizer = tokenizer
        self.template = template

    def render(self, messages: list[dict], generation_prompt: bool) -> str:
        return self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=generation_prompt, chat_template=self.template
        )

    def encode(self, text: str) -> tuple[list[int], list[tuple[int, int]]]:
        encoded = self.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        return list(encoded["input_ids"]), [(int(a), int(b)) for a, b in encoded["offset_mapping"]]


def _common_prefix(first: str, second: str) -> int:
    length = 0
    for left, right in zip(first, second):
        if left != right:
            break
        length += 1
    return length


def _content_span(text: str, sentinel_text: str) -> tuple[int, int]:
    """Where a render differs from the same render with one turn's content replaced by the sentinel."""
    prefix = _common_prefix(text, sentinel_text)
    suffix = _common_prefix(text[::-1], sentinel_text[::-1])
    return prefix, len(text) - suffix


def _turn_char_span(renderer: _ChatRenderer, msgs: list[dict], index: int, full: str) -> tuple[int, int] | None:
    """The characters of `full` scored for assistant turn `index`: from the generation prompt end to the turn end."""
    sentinel_msgs = msgs[:index] + [{**msgs[index], "content": SENTINEL}] + msgs[index + 1 :]
    prompt = renderer.render(msgs[:index], True) if index else None
    as_last = renderer.render(msgs[: index + 1], False)
    full_sentinel = renderer.render(sentinel_msgs, False)
    last_sentinel = renderer.render(sentinel_msgs[: index + 1], False)
    start_full, end_full = _content_span(full, full_sentinel)
    start_last, end_last = _content_span(as_last, last_sentinel)
    if start_full > end_full or start_last > end_last:
        return None
    turn_end = as_last[end_last:]
    if full[end_full : end_full + len(turn_end)] != turn_end:
        return None
    end = end_full + len(turn_end)
    if prompt is not None and full.startswith(prompt) and len(prompt) <= start_full:
        return len(prompt), end
    return start_full, end


def _label_chat(renderer: _ChatRenderer, messages: list[_Message]) -> Example | None:
    """Ids and labels with every assistant turn supervised; None when no turn is scored or located."""
    turns = [i for i, m in enumerate(messages) if m.role == "assistant"]
    if not turns:
        return None
    msgs = [m.as_dict() for m in messages]
    full = renderer.render(msgs, False)
    ids, offsets = renderer.encode(full)
    labels = [IGNORE_INDEX] * len(ids)
    scored = False
    for index in turns:
        try:
            span = _turn_char_span(renderer, msgs, index, full)
        except Exception:  # noqa: BLE001 - a template that rejects the auxiliary renders skips the row
            return None
        if span is None:
            return None
        start, end = span
        hit = [p for p, (a, b) in enumerate(offsets) if b > a and b > start and a < end]
        if not hit:
            continue
        for position in range(hit[0], hit[-1] + 1):
            labels[position] = ids[position]
        scored = True
    return Example(ids, labels) if scored else None


def _chat_example(renderer: _ChatRenderer, row: dict, dataset_type: dict) -> Example | None:
    try:
        messages = chat_messages(row, dataset_type)
    except (ValueError, TypeError):
        return None
    try:
        return _label_chat(renderer, messages)
    except Exception:  # noqa: BLE001 - a template that rejects the row skips it
        return None


def _keep(example: Example | None, vocab_size: int, max_len: int) -> Example | None:
    if example is None or not example.input_ids:
        return None
    if any(not 0 <= token < vocab_size for token in example.input_ids):
        logger.warning("dropping a row with token ids outside the vocabulary")
        return None
    if all(label == IGNORE_INDEX for label in example.labels[1:]) or len(example.input_ids) > max_len:
        return None
    return example


def tokenise_rows(rows: list[dict], dataset_type: dict, tokenizer, max_len: int) -> list[Example]:
    """Tokenise rows exactly as the validator builds its eval set, dropping the rows it drops.

    Instruct rows when the dataset type has field_instruction, chat rows when it has chat_column.
    """
    if dataset_type.get("field_instruction"):
        raw = _instruct_examples(rows, dataset_type, tokenizer)
    elif dataset_type.get("chat_column"):
        renderer = _ChatRenderer(tokenizer, resolve_chat_template(dataset_type.get("chat_template"), tokenizer))
        raw = [_chat_example(renderer, row, dataset_type) for row in rows]
    else:
        raise ValueError("dataset type has neither field_instruction nor chat_column")
    vocab_size = len(tokenizer)
    kept = (_keep(example, vocab_size, max_len) for example in raw)
    return [example for example in kept if example is not None]


def _read_rows(path: Path) -> list[dict]:
    text = Path(path).read_text(encoding="utf-8")
    try:
        rows = json.loads(text)
    except ValueError:
        rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    if not isinstance(rows, list):
        raise ValueError(f"{path} does not hold a list of rows")
    return [row for row in rows if isinstance(row, dict)]


def load_train_examples(task: Task, tokenizer, max_len: int, token_budget: int, seed: int = 0) -> list[Example]:
    """Shuffle the train rows with the seed and tokenise them until token_budget tokens are collected."""
    rows = _read_rows(task.train_path)
    order = list(range(len(rows)))
    random.Random(seed).shuffle(order)
    examples: list[Example] = []
    tokens = 0
    for start in range(0, len(order), _TOKENISE_CHUNK):
        chunk = [rows[i] for i in order[start : start + _TOKENISE_CHUNK]]
        for example in tokenise_rows(chunk, task.dataset_type, tokenizer, max_len):
            examples.append(example)
            tokens += len(example.input_ids)
            if tokens >= token_budget:
                return examples
    logger.info("train split exhausted at %d tokens (budget %d)", tokens, token_budget)
    return examples


def batch_indices(examples: list[Example], max_tokens: int, shuffle: bool, seed: int = 0) -> list[list[int]]:
    """Groups of example indices of similar length; each group's padded size is at most max_tokens.

    A single example longer than max_tokens forms a group of its own.
    """
    rng = random.Random(seed)
    order = list(range(len(examples)))
    if shuffle:
        rng.shuffle(order)
    order.sort(key=lambda i: -len(examples[i].input_ids))
    groups: list[list[int]] = []
    current: list[int] = []
    longest = 0
    for i in order:
        length = len(examples[i].input_ids)
        if current and (len(current) + 1) * longest > max_tokens:
            groups.append(current)
            current = []
        if not current:
            longest = length
        current.append(i)
    if current:
        groups.append(current)
    if shuffle:
        rng.shuffle(groups)
    return groups


def regroup(examples: list[Example], groups: list[list[int]], max_tokens: int, seed: int = 0) -> list[list[int]]:
    """The example indices of `groups` grouped again by batch_indices for a new max_tokens (shuffled with seed)."""
    rest = [i for group in groups for i in group]
    return [[rest[i] for i in group] for group in batch_indices([examples[i] for i in rest], max_tokens, True, seed)]


def in_vocabulary(examples: list[Example], rows: int) -> list[Example]:
    """The examples whose token ids all index one of `rows` embedding rows. A tokenizer can know more ids than the
    embedding has rows; on CUDA such an id can raise a device-side assertion, after which every CUDA call fails."""
    return [e for e in examples if e.input_ids and min(e.input_ids) >= 0 and max(e.input_ids) < rows]


def collate(examples: list[Example], indices: list[int], device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Right-padded (input_ids, labels, attention_mask); padding and position 0 carry label -100."""
    width = max(len(examples[i].input_ids) for i in indices)
    input_ids = torch.zeros(len(indices), width, dtype=torch.long)
    labels = torch.full((len(indices), width), IGNORE_INDEX, dtype=torch.long)
    mask = torch.zeros(len(indices), width, dtype=torch.long)
    for row, i in enumerate(indices):
        ids, lab = examples[i].input_ids, examples[i].labels
        input_ids[row, : len(ids)] = torch.tensor(ids)
        labels[row, : len(lab)] = torch.tensor(lab)
        mask[row, : len(ids)] = 1
    labels[:, 0] = IGNORE_INDEX
    return input_ids.to(device), labels.to(device), mask.to(device)


def batches(
    examples: list[Example], max_tokens: int, device, shuffle: bool, seed: int = 0
) -> Iterator[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Length-bucketed padded batches of (input_ids, labels, attention_mask)."""
    for indices in batch_indices(examples, max_tokens, shuffle, seed):
        yield collate(examples, indices, device)
