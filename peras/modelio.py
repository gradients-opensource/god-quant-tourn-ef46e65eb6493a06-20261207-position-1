"""Tensor inventory of an input model (safetensors headers, no tensor data) and local model loading."""

from __future__ import annotations

import json
import logging
import math
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from peras import liger

logger = logging.getLogger("peras")

EMBEDDING_MARKER = "embed_tokens"
LM_HEAD_WEIGHT = "lm_head.weight"
WEIGHT_SUFFIX = ".weight"
SINGLE_FILE = "model.safetensors"
INDEX_FILE = "model.safetensors.index.json"
_MAX_HEADER_BYTES = 256 * 1024 * 1024
_MAX_REPORTED = 8


@dataclass(frozen=True)
class TensorInfo:
    """One tensor of a safetensors file. begin and end are byte offsets relative to the file's data start."""

    name: str
    dtype: str
    shape: tuple[int, ...]
    file: Path
    begin: int
    end: int

    @property
    def numel(self) -> int:
        return math.prod(self.shape)


def read_safetensors_header(path: Path) -> tuple[dict[str, TensorInfo], int]:
    """Parse a safetensors header in pure Python: returns the tensors in file order and the data start offset."""
    path = Path(path)
    with open(path, "rb") as handle:
        raw_length = handle.read(8)
        if len(raw_length) != 8:
            raise ValueError(f"{path}: file too short for a safetensors header")
        (length,) = struct.unpack("<Q", raw_length)
        if length > _MAX_HEADER_BYTES:
            raise ValueError(f"{path}: implausible header length {length}")
        raw_header = handle.read(length)
    if len(raw_header) != length:
        raise ValueError(f"{path}: truncated safetensors header")
    header = json.loads(raw_header.decode("utf-8"))
    tensors: dict[str, TensorInfo] = {}
    for name, entry in header.items():
        if name == "__metadata__":
            continue
        begin, end = entry["data_offsets"]
        tensors[name] = TensorInfo(name, entry["dtype"], tuple(entry["shape"]), path, int(begin), int(end))
    return tensors, 8 + length


def _bf16_bits(tensor: torch.Tensor) -> np.ndarray:
    """The bf16 bit patterns of a float tensor as a flat-shaped uint16 array (round to nearest even)."""
    bf16 = tensor.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
    return bf16.view(torch.int16).numpy().view(np.uint16)


def served_files(model_dir: Path, files: list[Path]) -> list[Path]:
    """The safetensors files that transformers loads and the validator's fixed-track structure check reads
    (HfApi.get_safetensors_metadata): model.safetensors when it exists, else the files the index names, else all of
    them. Other files (the consolidated.safetensors of the mistralai repositories, a second copy of the weights under
    other names) are left out with a warning."""
    single = Path(model_dir) / SINGLE_FILE
    chosen = files
    if single.is_file():
        chosen = [single]
    elif (Path(model_dir) / INDEX_FILE).is_file():
        index = json.loads((Path(model_dir) / INDEX_FILE).read_text(encoding="utf-8"))
        named = set(index.get("weight_map", {}).values())
        chosen = [p for p in files if p.name in named] or files
    ignored = [p.name for p in files if p not in chosen]
    if ignored:
        logger.warning("safetensors files that the loader does not read are ignored: %s", ignored[:_MAX_REPORTED])
    return chosen


class BaseModel:
    """The input model's config and tensor inventory, read from its directory without loading weights.

    Lenient where the validator's freeform output check is: a tensor named in two files is taken from the later file
    (the check merges the headers in file order), so constructing a BaseModel never stops the lossless R0.

    served_only: only the files of served_files, as the fixed track needs (its output must hold exactly the tensors
    the validator expects from those files). Without it every *.safetensors file counts, as in the validator's
    freeform decoded-output check, which globs them all."""

    def __init__(self, model_dir: Path, served_only: bool = False):
        self.model_dir = Path(model_dir)
        config_path = self.model_dir / "config.json"
        if not config_path.is_file():
            raise FileNotFoundError(f"no config.json in {self.model_dir}")
        self.config: dict = json.loads(config_path.read_text(encoding="utf-8"))
        files = sorted(p for p in self.model_dir.glob("*.safetensors") if p.is_file())
        if not files:
            raise FileNotFoundError(f"no *.safetensors file in {self.model_dir}")
        if served_only:
            files = served_files(self.model_dir, files)
        self.tensors: dict[str, TensorInfo] = {}
        for file in files:
            infos, _ = read_safetensors_header(file)
            for name, info in infos.items():
                if name in self.tensors:
                    logger.warning(
                        "tensor %s appears in %s and %s: using the later file",
                        name,
                        self.tensors[name].file.name,
                        file.name,
                    )
                self.tensors[name] = info
        self._data_start = {file: read_safetensors_header(file)[1] for file in files}
        self.bf16_bytes = sum(info.numel for info in self.tensors.values()) * 2
        self.embedding_name = self._find_embedding()
        self.tied = self._decide_tied()

    def _find_embedding(self) -> str | None:
        """The input embedding's tensor name: the only *embed_tokens* tensor; among several, the first 2-D one with
        vocab_size rows (else the first); None when there is none."""
        names = [name for name in self.tensors if EMBEDDING_MARKER in name]
        if len(names) > 1:
            vocab = self.config.get("vocab_size")
            fitting = [n for n in names if len(self.tensors[n].shape) == 2 and self.tensors[n].shape[0] == vocab]
            logger.warning("%d tensors named like *%s*: using %s", len(names), EMBEDDING_MARKER, (fitting or names)[0])
            names = fitting or names
        if not names:
            logger.warning("no tensor named like *%s*", EMBEDDING_MARKER)
        return names[0] if names else None

    def _decide_tied(self) -> bool:
        """Tied as the validator decides: the config key when present, else whether the model stores a head. An untied
        config without a stored head can only serve the embedding as its head, so it counts as tied."""
        tied = self.config.get("tie_word_embeddings")
        if tied is None:
            tied = LM_HEAD_WEIGHT not in self.tensors
        if not tied and LM_HEAD_WEIGHT not in self.tensors:
            logger.warning("%s is missing although the model is untied: treating it as tied", LM_HEAD_WEIGHT)
            tied = True
        return bool(tied)

    def quantised_names(self) -> list[str]:
        """The 2-D weights that the fixed track quantises, in file order."""
        return [
            name
            for name, info in self.tensors.items()
            if len(info.shape) == 2
            and name.endswith(WEIGHT_SUFFIX)
            and EMBEDDING_MARKER not in name
            and name != LM_HEAD_WEIGHT
        ]

    def read(self, name: str) -> torch.Tensor:
        """The tensor in its stored dtype on the CPU."""
        from safetensors import safe_open

        info = self._info(name)
        with safe_open(str(info.file), framework="pt", device="cpu") as handle:
            return handle.get_tensor(name)

    def read_bits(self, name: str) -> np.ndarray:
        """The tensor as bf16 bit patterns (uint16, tensor shape).

        A BF16 tensor comes back as a read-only memory map of its bytes in the file, so nothing is read until it is
        used; other float dtypes are read and rounded to nearest even."""
        info = self._info(name)
        if info.dtype != "BF16":
            return _bf16_bits(self.read(name))
        count = info.numel
        offset = self._data_start[info.file] + info.begin
        if info.end - info.begin != 2 * count or info.file.stat().st_size < offset + 2 * count:
            raise ValueError(f"{info.file}: tensor {name} is truncated")
        if count == 0:
            return np.zeros(info.shape, dtype="<u2")
        return np.memmap(info.file, dtype="<u2", mode="r", offset=offset, shape=tuple(info.shape))

    def _info(self, name: str) -> TensorInfo:
        try:
            return self.tensors[name]
        except KeyError:
            raise KeyError(f"tensor {name!r} is not in {self.model_dir}") from None


def _dtype_keyword() -> str:
    import transformers

    major = int(transformers.__version__.split(".")[0])
    return "dtype" if major >= 5 else "torch_dtype"


def default_dtype(device) -> torch.dtype:
    """bfloat16 on CUDA; float32 elsewhere, where bf16 matmuls are several times slower and the bf16 weights are
    represented exactly in float32 anyway."""
    return torch.bfloat16 if torch.device(device).type == "cuda" else torch.float32


def free_cuda_bytes(device) -> int:
    """Free memory of a CUDA device in bytes, read after emptying PyTorch's cache: cudaMemGetInfo counts cached blocks
    as used, although PyTorch reuses them for its own next allocations."""
    torch.cuda.empty_cache()
    free, _ = torch.cuda.mem_get_info(device)
    return int(free)


def attention_softcap(config: dict) -> float | None:
    """The attention-score soft cap of a config (attn_logit_softcapping, also inside text_config), None when absent,
    null or not positive."""
    for scope in (config, config.get("text_config")):
        value = scope.get("attn_logit_softcapping") if isinstance(scope, dict) else None
        if isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0:
            return float(value)
    return None


def named_attention(config: dict) -> str | None:
    """The attention implementation a config.json names (attn_implementation or _attn_implementation, also inside
    text_config), None when it names none. transformers 5.17 takes such a key as a request (configuration_utils.py
    lines 331 and 338-342), and a request for flash_attention_2 or 3 raises ImportError where neither flash_attn nor
    the kernels package is installed, as in our image."""
    for scope in (config, config.get("text_config")):
        for key in ("attn_implementation", "_attn_implementation"):
            value = scope.get(key) if isinstance(scope, dict) else None
            if isinstance(value, str) and value:
                return value
    return None


def load_model(model_dir: Path, device, dtype: torch.dtype | None = None, tie_head: bool = False):
    """Load the model and its fast tokenizer from a local directory only; returns (model in eval mode, tokenizer).

    dtype: default default_dtype(device). tie_head: the base is tied (BaseModel.tied); the head is then made the
    embedding parameter even where the files store a different lm_head.weight, as the validator's vLLM serves a
    tied base. A config with an attention soft cap (Gemma 2) gets the eager attention: the sdpa attention that
    transformers picks otherwise has no soft cap and silently computes another model than the one vLLM serves.

    When the load fails and the config names an attention implementation (named_attention), the model is loaded
    again from a config whose implementation is reset to the one chosen here: eager for a soft cap, else none, which
    transformers resolves to sdpa (or eager for a model without sdpa). vLLM ignores the key, so the function is the
    same; the failure is logged."""
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    dtype = default_dtype(device) if dtype is None else dtype
    path = str(model_dir)
    extra = {}
    config_path = Path(model_dir) / "config.json"
    stored = json.loads(config_path.read_text(encoding="utf-8")) if config_path.is_file() else {}
    if attention_softcap(stored) is not None:
        extra["attn_implementation"] = "eager"
    options = {"local_files_only": True, "trust_remote_code": False, _dtype_keyword(): dtype}
    try:
        model = AutoModelForCausalLM.from_pretrained(path, **options, **extra)
    except Exception as exc:
        named = named_attention(stored)
        if named is None:
            raise
        chosen = extra.get("attn_implementation")
        logger.warning(
            "the config names the attention implementation %r, which cannot be loaded here (%s: %s): loading with %s",
            named,
            type(exc).__name__,
            exc,
            chosen or "the default of transformers",
        )
        config = AutoConfig.from_pretrained(path, local_files_only=True, trust_remote_code=False)
        config._attn_implementation = chosen
        model = AutoModelForCausalLM.from_pretrained(path, config=config, **options)
    if tie_head:
        tie_output_embedding(model)
    model = model.to(device).eval()
    liger.apply(model, device)  # nothing unless PERAS_LIGER=1 and the model is on CUDA (peras/liger.py)
    tokenizer = AutoTokenizer.from_pretrained(path, use_fast=True, local_files_only=True, trust_remote_code=False)
    if not getattr(tokenizer, "is_fast", False):
        raise TypeError(f"the tokenizer in {path} is not a fast tokenizer")
    return model, tokenizer


def tie_output_embedding(model) -> bool:
    """Make the output head share the input embedding parameter; True when it had to be re-tied."""
    embedding, head = model.get_input_embeddings(), model.get_output_embeddings()
    if embedding is None or head is None or head.weight is embedding.weight:
        return False
    if tuple(head.weight.shape) != tuple(embedding.weight.shape):
        logger.warning(
            "head %s and embedding %s differ in shape: not tied",
            tuple(head.weight.shape),
            tuple(embedding.weight.shape),
        )
        return False
    logger.warning("the base is tied but the loaded head is a separate tensor: serving the embedding as the head")
    head.weight = embedding.weight
    return True


def linear_modules(model, base: BaseModel) -> dict[str, torch.nn.Linear]:
    """Map every quantised tensor name to the nn.Linear that owns it; raises naming those that do not resolve."""
    modules: dict[str, torch.nn.Linear] = {}
    missing: list[str] = []
    for name in base.quantised_names():
        try:
            module = model.get_submodule(name[: -len(WEIGHT_SUFFIX)])
        except AttributeError:
            missing.append(name)
            continue
        if isinstance(module, torch.nn.Linear):
            modules[name] = module
        else:
            missing.append(name)
    if missing:
        shown = ", ".join(missing[:_MAX_REPORTED])
        raise ValueError(f"{len(missing)} tensor names do not resolve to an nn.Linear in the model: {shown}")
    return modules


def decoder_layers(model) -> list[torch.nn.Module]:
    """The transformer blocks: model.model.layers, else the longest ModuleList found in the model."""
    inner = getattr(model, "model", None)
    layers = getattr(inner, "layers", None)
    if isinstance(layers, torch.nn.ModuleList) and len(layers) > 0:
        return list(layers)
    candidates = [m for m in model.modules() if isinstance(m, torch.nn.ModuleList) and len(m) > 0]
    if not candidates:
        raise ValueError("the model has no ModuleList of decoder blocks")
    return list(max(candidates, key=len))
