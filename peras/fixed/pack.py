"""Dense bit packing and the compressed-tensors pack-quantized checkpoint (model.safetensors + config.json).

Packing: every line (an output row of the codes, or a group column of the zero points) is a little-endian bitstream;
element j occupies bits [j * b, (j + 1) * b), least significant bit first, and stream bit k is bit k % 32 of word
k // 32. Words are stored as int32. A b-bit field may straddle two words.
"""

from __future__ import annotations

import json
import logging
import math
import os
import struct
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

import torch

from peras import selfcheck
from peras.contract import FixedSpec
from peras.fixed.grid import QuantisedWeight, bf16_scale
from peras.modelio import LM_HEAD_WEIGHT, WEIGHT_SUFFIX, BaseModel, read_safetensors_header

logger = logging.getLogger("peras")

WORD_BITS = 32
WORD_MASK = (1 << WORD_BITS) - 1
DEFAULT_CHUNK_ELEMENTS = 1 << 24
MODEL_FILE = "model.safetensors"
CONFIG_FILE = "config.json"
HEADER_ALIGN = 8
TEMP_SUFFIX = ".partial"
COMPRESSED_TENSORS_VERSION = "0.19.0"

_ITEM_BYTES = {"I64": 8, "I32": 4, "BF16": 2}


class CheckpointError(ValueError):
    """A written checkpoint does not match what the validator expects."""


# --------------------------------------------------------------------------------------------------------------
# bit packing


def _words(count: int, bits: int) -> int:
    return math.ceil(count * bits / WORD_BITS)


def _check_bits(bits: int) -> None:
    if not 1 <= bits <= 8:
        raise ValueError(f"bits {bits} not in 1..8")


def _pack_rows(codes: torch.Tensor, bits: int) -> torch.Tensor:
    """Pack each row of codes [R, N] into int32 [R, ceil(N * b / 32)]."""
    rows, count = codes.shape
    n_words = _words(count, bits)
    position = torch.arange(count, device=codes.device, dtype=torch.int64) * bits
    word = position // WORD_BITS
    shifted = codes.to(torch.int64) << (position % WORD_BITS)
    out = torch.zeros(rows, n_words + 1, dtype=torch.int64, device=codes.device)
    out.index_add_(1, word, shifted & WORD_MASK)
    out.index_add_(1, word + 1, shifted >> WORD_BITS)
    out = out[:, :n_words]
    return torch.where(out >= 1 << 31, out - (1 << WORD_BITS), out).to(torch.int32)


def _unpack_rows(packed: torch.Tensor, bits: int, count: int) -> torch.Tensor:
    """Inverse of _pack_rows: uint8 codes [R, count]."""
    rows, n_words = packed.shape
    if n_words < _words(count, bits):
        raise ValueError(f"{n_words} words cannot hold {count} fields of {bits} bits")
    words = packed.to(torch.int64) & WORD_MASK
    words = torch.cat([words, torch.zeros(rows, 1, dtype=torch.int64, device=packed.device)], dim=1)
    position = torch.arange(count, device=packed.device, dtype=torch.int64) * bits
    word = position // WORD_BITS
    shift = position % WORD_BITS
    mask = (1 << bits) - 1
    low = words[:, word] >> shift
    high = (words[:, word + 1] & mask) << (WORD_BITS - shift)
    return ((low | high) & mask).to(torch.uint8)


def pack_lines(codes: torch.Tensor, bits: int, axis: int = 1, chunk_elements: int = DEFAULT_CHUNK_ELEMENTS):
    """Pack 2-D unsigned codes along `axis` into int32. axis=1: [R, N] -> [R, ceil(N b / 32)] (weight_packed);
    axis=0: [N, C] -> [ceil(N b / 32), C] (weight_zero_point)."""
    _check_bits(bits)
    if codes.dim() != 2 or axis not in (0, 1):
        raise ValueError(f"codes must be 2-D and axis 0 or 1, got shape {tuple(codes.shape)} axis {axis}")
    if codes.numel() and (int(codes.min()) < 0 or int(codes.max()) >= 1 << bits):
        raise ValueError(f"codes outside [0, {(1 << bits) - 1}]")
    lines = codes.t() if axis == 0 else codes
    rows, count = lines.shape
    step = max(1, chunk_elements // max(1, count))
    parts = [_pack_rows(lines[start : start + step], bits) for start in range(0, rows, step)]
    packed = torch.cat(parts) if parts else torch.zeros(0, _words(count, bits), dtype=torch.int32)
    return packed.t().contiguous() if axis == 0 else packed


def unpack_lines(
    packed: torch.Tensor, bits: int, count: int, axis: int = 1, chunk_elements: int = DEFAULT_CHUNK_ELEMENTS
) -> torch.Tensor:
    """Inverse of pack_lines: `count` is the number of elements per line (in_features for weight_packed,
    out_features for weight_zero_point). Returns uint8 codes."""
    _check_bits(bits)
    if packed.dim() != 2 or axis not in (0, 1):
        raise ValueError(f"packed must be 2-D and axis 0 or 1, got shape {tuple(packed.shape)} axis {axis}")
    lines = packed.t() if axis == 0 else packed
    rows = lines.shape[0]
    step = max(1, chunk_elements // max(1, count))
    parts = [_unpack_rows(lines[start : start + step], bits, count) for start in range(0, rows, step)]
    codes = torch.cat(parts) if parts else torch.zeros(0, count, dtype=torch.uint8)
    return codes.t().contiguous() if axis == 0 else codes


# --------------------------------------------------------------------------------------------------------------
# checkpoint


@dataclass(frozen=True)
class _Entry:
    """One tensor of the checkpoint; `produce` returns it as a CPU tensor of the declared dtype and shape."""

    name: str
    dtype: str
    shape: tuple[int, ...]
    produce: Callable[[], torch.Tensor]

    @property
    def nbytes(self) -> int:
        return math.prod(self.shape) * _ITEM_BYTES[self.dtype]


def quantization_config(spec: FixedSpec) -> dict:
    """The quantization_config block of a compressed-tensors pack-quantized checkpoint for this spec."""
    weights = {
        "type": "int",
        "strategy": "group",
        "num_bits": spec.weight_bits,
        "group_size": spec.group_size,
        "symmetric": spec.symmetric,
        "actorder": None,
        "dynamic": False,
        "observer": "memoryless_minmax",
        "observer_kwargs": {},
        "block_structure": None,
        "scale_dtype": "torch.bfloat16",
        "zp_dtype": "torch.int8",
    }
    return {
        "quant_method": "compressed-tensors",
        "format": "pack-quantized",
        "ignore": ["lm_head"],
        "kv_cache_scheme": None,
        "quantization_status": "compressed",
        "version": COMPRESSED_TENSORS_VERSION,
        "global_compression_ratio": None,
        "sparsity_config": {},
        "transform_config": {},
        "config_groups": {
            "group_0": {
                "targets": ["Linear"],
                "format": "pack-quantized",
                "input_activations": None,
                "output_activations": None,
                "weights": weights,
            }
        },
    }


def checkpoint_config(base: BaseModel, spec: FixedSpec) -> dict:
    """The input model's config with only quantization_config added (replaced if the input carries one)."""
    config = json.loads(json.dumps(base.config))
    config["quantization_config"] = quantization_config(spec)
    return config


def _validated_layer(name: str, layer: QuantisedWeight, shape: tuple[int, ...], spec: FixedSpec) -> QuantisedWeight:
    codes, zero, scale = layer
    out_features, in_features = shape
    groups = in_features // spec.group_size
    expected = {"codes": (out_features, in_features), "zero": (out_features, groups), "scale": (out_features, groups)}
    for label, tensor in (("codes", codes), ("zero", zero), ("scale", scale)):
        if tuple(tensor.shape) != expected[label]:
            raise CheckpointError(f"{name}: {label} has shape {tuple(tensor.shape)}, expected {expected[label]}")
    if not torch.isfinite(scale.float()).all() or not bool((scale.float() > 0).all()):
        raise CheckpointError(f"{name}: scales must be finite and positive")
    if spec.symmetric and bool((zero.to(torch.int64) != 1 << (spec.weight_bits - 1)).any()):
        raise CheckpointError(f"{name}: a symmetric checkpoint needs every zero point at {1 << (spec.weight_bits - 1)}")
    return layer


def _layer_entries(name: str, layer: QuantisedWeight, shape: tuple[int, ...], spec: FixedSpec) -> list[_Entry]:
    layer = _validated_layer(name, layer, shape, spec)
    bits, (out_features, in_features) = spec.weight_bits, shape
    groups = in_features // spec.group_size
    prefix = name[: -len(WEIGHT_SUFFIX)]
    entries = [
        _Entry(
            f"{prefix}.weight_packed",
            "I32",
            (out_features, _words(in_features, bits)),
            lambda: pack_lines(layer.codes, bits, axis=1).cpu(),
        ),
        _Entry(
            f"{prefix}.weight_scale",
            "BF16",
            (out_features, groups),
            lambda: bf16_scale(layer.scale).to(torch.bfloat16).cpu(),
        ),
        _Entry(
            f"{prefix}.weight_shape",
            "I64",
            (2,),
            lambda: torch.tensor([out_features, in_features], dtype=torch.int64),
        ),
    ]
    if not spec.symmetric:
        entries.append(
            _Entry(
                f"{prefix}.weight_zero_point",
                "I32",
                (_words(out_features, bits), groups),
                lambda: pack_lines(layer.zero, bits, axis=0).cpu(),
            )
        )
    return entries


def _free_entry(name: str, shape: tuple[int, ...], value: torch.Tensor | None, base: BaseModel) -> _Entry:
    if value is not None and tuple(value.shape) != shape:
        raise CheckpointError(f"{name}: free tensor has shape {tuple(value.shape)}, expected {shape}")

    def produce() -> torch.Tensor:
        tensor = base.read(name) if value is None else value
        tensor = tensor.detach().to(device="cpu", dtype=torch.bfloat16)
        if not torch.isfinite(tensor).all():
            raise CheckpointError(f"{name}: free tensor has non-finite values")
        return tensor

    return _Entry(name, "BF16", shape, produce)


def _entries(
    base: BaseModel, spec: FixedSpec, layers: Mapping[str, QuantisedWeight], free_tensors: Mapping[str, torch.Tensor]
) -> list[_Entry]:
    """Every tensor of the checkpoint in canonical order: wider dtypes first, then by name."""
    quantised = set(base.quantised_names())
    missing = sorted(quantised - set(layers))
    if missing:
        raise CheckpointError(f"{len(missing)} quantised layers missing, first {missing[0]}")
    defaulted = []
    entries: list[_Entry] = []
    for name, info in base.tensors.items():
        if name in quantised:
            entries.extend(_layer_entries(name, layers[name], info.shape, spec))
        elif base.tied and name == LM_HEAD_WEIGHT:
            continue
        else:
            if name not in free_tensors:
                defaulted.append(name)
            entries.append(_free_entry(name, info.shape, free_tensors.get(name), base))
    if defaulted:
        logger.warning("%d free tensors not supplied, written from the input model: %s", len(defaulted), defaulted[:5])
    return sorted(entries, key=lambda e: (-_ITEM_BYTES[e.dtype], e.name))


def _header_bytes(entries: list[_Entry]) -> bytes:
    header: dict[str, object] = {"__metadata__": {"format": "pt"}}
    offset = 0
    for entry in entries:
        header[entry.name] = {
            "dtype": entry.dtype,
            "shape": list(entry.shape),
            "data_offsets": [offset, offset + entry.nbytes],
        }
        offset += entry.nbytes
    raw = json.dumps(header, separators=(",", ":")).encode("utf-8")
    return raw + b" " * (-len(raw) % HEADER_ALIGN)


def _tensor_bytes(entry: _Entry, tensor: torch.Tensor) -> bytes:
    torch_dtype = {"I64": torch.int64, "I32": torch.int32, "BF16": torch.bfloat16}[entry.dtype]
    if tensor.dtype != torch_dtype or tuple(tensor.shape) != entry.shape:
        raise CheckpointError(
            f"{entry.name}: produced {tensor.dtype}{tuple(tensor.shape)}, declared {entry.dtype}{entry.shape}"
        )
    tensor = tensor.contiguous().cpu()
    if torch_dtype == torch.bfloat16:
        tensor = tensor.view(torch.int16)
    return tensor.numpy().tobytes()


def _write_safetensors(path: Path, entries: list[_Entry]) -> None:
    if sys.byteorder != "little":
        raise CheckpointError("writing safetensors needs a little-endian host")
    header = _header_bytes(entries)
    temp = path.with_name(path.name + TEMP_SUFFIX)
    with open(temp, "wb") as handle:
        handle.write(struct.pack("<Q", len(header)))
        handle.write(header)
        for entry in entries:
            handle.write(_tensor_bytes(entry, entry.produce()))
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temp, path)


def _layout_problem(path: Path) -> str | None:
    infos, data_start = read_safetensors_header(path)
    cursor = 0
    for info in sorted(infos.values(), key=lambda i: (i.begin, i.end)):
        if info.begin != cursor:
            return f"tensor {info.name} starts at {info.begin}, expected {cursor}"
        cursor = info.end
    if cursor != path.stat().st_size - data_start:
        return f"tensor data ends at {cursor}, file holds {path.stat().st_size - data_start} data bytes"
    return None


def verify_checkpoint(directory: Path, base: BaseModel, spec: FixedSpec) -> None:
    """Raise CheckpointError unless the directory's model.safetensors and config.json pass the local ports of the
    validator's structural and config checks and the safetensors layout rules."""
    directory = Path(directory)
    model_path, config_path = directory / MODEL_FILE, directory / CONFIG_FILE
    infos, _ = read_safetensors_header(model_path)
    actual = {name: (info.dtype, info.shape) for name, info in infos.items()}
    base_map = {name: (info.dtype, info.shape) for name, info in base.tensors.items()}
    expected = selfcheck.expected_fixed_tensors(
        base_map, base.config, spec.weight_bits, spec.group_size, spec.symmetric
    )
    config = json.loads(config_path.read_text(encoding="utf-8"))
    problem = (
        selfcheck.check_fixed_tensors(actual, expected)
        or _layout_problem(model_path)
        or selfcheck.check_quantization_config(config, spec.weight_bits, spec.group_size, spec.symmetric)
        or selfcheck.check_config_drift(config, base.config)
    )
    if problem is not None:
        raise CheckpointError(problem)


def _verify_sample(directory: Path, name: str, layer: QuantisedWeight, spec: FixedSpec) -> None:
    """Read one written layer back and compare it with its source."""
    layers, _ = read_checkpoint(directory, spec.weight_bits, names=[name])
    written = layers[name]
    same = (
        torch.equal(written.codes, layer.codes.cpu().to(torch.uint8))
        and torch.equal(written.zero, layer.zero.cpu().to(torch.uint8))
        and torch.equal(written.scale, bf16_scale(layer.scale).cpu())
    )
    if not same:
        raise CheckpointError(f"{name}: the layer read back differs from the one written")


def write_checkpoint(
    base: BaseModel,
    spec: FixedSpec,
    layers: Mapping[str, QuantisedWeight],
    free_tensors: Mapping[str, torch.Tensor],
    directory: Path,
) -> dict[str, Path]:
    """Write model.safetensors and config.json into directory, verify them, and return {published name: path}.

    layers maps each quantised tensor name ("<prefix>.weight") to its codes, zero points and scales; free_tensors maps
    the other tensor names to their values (cast to bf16; absent ones are copied from the input model). A tied model
    gets no lm_head.weight. Raises CheckpointError when the result would not pass the validator's checks."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    entries = _entries(base, spec, layers, free_tensors)
    model_path, config_path = directory / MODEL_FILE, directory / CONFIG_FILE
    _write_safetensors(model_path, entries)
    config_text = json.dumps(checkpoint_config(base, spec), indent=2, ensure_ascii=False) + "\n"
    temp = config_path.with_name(config_path.name + TEMP_SUFFIX)
    temp.write_text(config_text, encoding="utf-8")
    os.replace(temp, config_path)
    verify_checkpoint(directory, base, spec)
    first = next(iter(base.quantised_names()), None)
    if first is not None:
        _verify_sample(directory, first, layers[first], spec)
    return {MODEL_FILE: model_path, CONFIG_FILE: config_path}


_PACKED_SUFFIXES = ("weight_packed", "weight_scale", "weight_shape", "weight_zero_point")


def read_checkpoint(
    directory: Path, bits: int, names: list[str] | None = None
) -> tuple[dict[str, QuantisedWeight], dict[str, torch.Tensor]]:
    """Unpack a written checkpoint: ({"<prefix>.weight": codes, zero points, float32 scales}, {name: bf16 tensor}).
    With `names`, only those quantised layers are read and no free tensors."""
    from safetensors import safe_open

    layers: dict[str, QuantisedWeight] = {}
    free: dict[str, torch.Tensor] = {}
    with safe_open(str(Path(directory) / MODEL_FILE), framework="pt", device="cpu") as handle:
        keys = list(handle.keys())
        prefixes = [k[: -len(".weight_packed")] for k in keys if k.endswith(".weight_packed")]
        wanted = None if names is None else {n[: -len(WEIGHT_SUFFIX)] for n in names}
        for prefix in prefixes:
            if wanted is not None and prefix not in wanted:
                continue
            out_features, in_features = (int(v) for v in handle.get_tensor(f"{prefix}.weight_shape").tolist())
            codes = unpack_lines(handle.get_tensor(f"{prefix}.weight_packed"), bits, in_features, axis=1)
            scale = handle.get_tensor(f"{prefix}.weight_scale").float()
            if f"{prefix}.weight_zero_point" in keys:
                zero = unpack_lines(handle.get_tensor(f"{prefix}.weight_zero_point"), bits, out_features, axis=0)
            else:
                zero = torch.full(scale.shape, 1 << (bits - 1), dtype=torch.uint8)
            layers[f"{prefix}.weight"] = QuantisedWeight(codes, zero, scale)
        if names is None:
            for key in keys:
                if key.rsplit(".", 1)[-1] not in _PACKED_SUFFIXES:
                    free[key] = handle.get_tensor(key)
    return layers, free
