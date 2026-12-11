"""Local ports of the validator's checks on a quant output. Every function returns None when the input passes and a
reason string otherwise; none of them deletes or changes anything and none needs the network.

Sources, all in gradients-ai/G.O.D (main; read on its branch quant-tournament before the merge of 20 Nov 2026):
trainer/quant_upload_check.py,
trainer/quant_decode/job.py, trainer/quant_decode/output_check.py, validator/evaluation/quant_structure.py,
validator/evaluation/quant_config_check.py and trainer/constants.py.
"""

import json
import math
import stat
import struct
from pathlib import Path, PurePosixPath

MANIFEST_NAME = "quant_manifest.json"
MANIFEST_MAX_FILES = 2048  # core/constants/quant.py:37
FORBIDDEN_SUFFIXES = (  # trainer/constants.py:116-132
    ".py",
    ".pyc",
    ".pyo",
    ".pyw",
    ".so",
    ".sh",
    ".bash",
    ".exe",
    ".dll",
    ".dylib",
    ".wasm",
    ".js",
    ".jar",
    ".class",
    ".dockerfile",
)
EXEC_BITS = stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH
TRACKS = ("fixed", "freeform")

HEADER_LENGTH_BYTES = 8
MAX_HEADER_BYTES = 100 * 1024 * 1024  # trainer/quant_decode/output_check.py:21
BF16 = "BF16"
BF16_BYTES = 2
BF16_EXPONENT_MASK = 0x7F80
SAFETENSORS_SUFFIX = ".safetensors"
INDEX_NAME = "model.safetensors.index.json"
METADATA_KEY = "__metadata__"
CHUNK_BYTES = 64 * 1024 * 1024
MAX_REPORTED = 5
STRUCTURAL_MAX_CHARS = 350

LM_HEAD = "lm_head.weight"
EMBEDDING_MARKER = "embed_tokens"
WEIGHT_SUFFIX = ".weight"
PACK_WORD_BITS = 32

FREE_CONFIG_KEYS = frozenset({"quantization_config", "transformers_version", "_name_or_path", "dtype", "torch_dtype"})
ACCEPTED_SCALE_DTYPES = (None, "torch.bfloat16")
DRIFT_VALUE_MAX_CHARS = 80

TensorMap = dict[str, tuple[str, tuple[int, ...]]]


# --------------------------------------------------------------------------------------------------------------
# manifest and artifact files


def _manifest_entries(manifest: object, task_id: str, track: str) -> list[tuple[str, int]] | str:
    """Validate the manifest object like QuantManifest (core/models/quant_artifact_models.py:24-59)."""
    if not isinstance(manifest, dict):
        return f"{MANIFEST_NAME} invalid: not a JSON object"
    if set(manifest) != {"version", "task_id", "track", "files"}:
        return f"{MANIFEST_NAME} invalid: keys {sorted(manifest)} are not version, task_id, track, files"
    version = manifest["version"]
    if isinstance(version, bool) or version != 1 or not isinstance(version, int):
        return f"{MANIFEST_NAME} invalid: version must be 1"
    if manifest["task_id"] != task_id:
        return f"manifest task_id {manifest['task_id']!r} is not this task"
    if manifest["track"] != track:
        return f"manifest track {manifest['track']!r} does not match {track}"
    files = manifest["files"]
    if not isinstance(files, list) or not 1 <= len(files) <= MANIFEST_MAX_FILES:
        return f"{MANIFEST_NAME} invalid: files must hold 1 to {MANIFEST_MAX_FILES} entries"
    entries: list[tuple[str, int]] = []
    for item in files:
        reason = _entry_problem(item)
        if reason is not None:
            return f"{MANIFEST_NAME} invalid: {reason}"
        entries.append((item["name"], item["bytes"]))
    names = [PurePosixPath(name) for name, _ in entries]
    if len(set(names)) != len(names):
        return f"{MANIFEST_NAME} invalid: file names must be unique"
    return entries


def _entry_problem(item: object) -> str | None:
    if not isinstance(item, dict) or set(item) != {"name", "bytes"}:
        return "each file needs exactly name and bytes"
    name, size = item["name"], item["bytes"]
    if not isinstance(name, str) or isinstance(size, bool) or not isinstance(size, int) or size < 0:
        return f"bad file entry {item!r}"
    path = PurePosixPath(name)
    if not name or name.startswith("/") or path.is_absolute():
        return f"file name {name!r} must be relative"
    if ".." in path.parts:
        return f"file name {name!r} must not contain '..'"
    if path == PurePosixPath(MANIFEST_NAME):
        return f"file name must not be {MANIFEST_NAME}"
    return None


def _read_manifest(output_dir: Path) -> tuple[object, int] | str:
    path = output_dir / MANIFEST_NAME
    if path.is_symlink() or not path.exists():
        return f"{MANIFEST_NAME} missing: the pipeline did not finish"
    if not path.is_file():
        return f"{MANIFEST_NAME} is not a regular file"
    try:
        raw = path.read_bytes()
        return json.loads(raw), len(raw)
    except (ValueError, OSError) as exc:
        return f"{MANIFEST_NAME} invalid: {str(exc)[:200]}"


def _listed_file_problem(output_dir: Path, root: Path, name: str, size_expected: int) -> str | None:
    path = output_dir / name
    if not path.exists() and not path.is_symlink():
        return f"listed file {name} is missing"
    if path.is_symlink() or path.resolve() != root / PurePosixPath(name):
        return f"listed file {name} is a symlink or under one"
    if not path.is_file():
        return f"listed file {name} is not a regular file"
    size = path.stat().st_size
    if size != size_expected:
        return f"listed file {name} is {size} bytes, manifest says {size_expected}"
    return None


def _artifact_file_problem(output_dir: Path, names: list[str]) -> str | None:
    """Port of check_artifact_files (trainer/quant_decode/job.py:288-302) over the kept files only (listed files and
    the manifest), since the validator runs it after pruning the unlisted ones."""
    kept = sorted({output_dir / MANIFEST_NAME} | {output_dir / name for name in names})
    for path in kept:
        rel = path.relative_to(output_dir)
        if path.is_symlink():
            return f"artifact file {rel} is a symlink"
        if not path.is_file():
            return f"artifact file {rel} is not a regular file"
        if path.suffix.lower() in FORBIDDEN_SUFFIXES:
            return f"artifact file {rel} has forbidden suffix {path.suffix}"
        if path.stat().st_mode & EXEC_BITS:
            return f"artifact file {rel} is executable"
    return None


def check_output(output_dir: Path, task_id: str, track: str, max_bytes: int | None) -> str | None:
    """Port of _check_quant_output (trainer/quant_upload_check.py:112-123) without the pruning: unlisted files are
    ignored, as the validator deletes them."""
    output_dir = Path(output_dir)
    try:
        return _check_output(output_dir, task_id, track, max_bytes)
    except OSError as exc:
        return f"output not accessible: {exc}"


def _check_output(output_dir: Path, task_id: str, track: str, max_bytes: int | None) -> str | None:
    if track not in TRACKS:
        return f"unknown track {track!r}"
    if output_dir.is_symlink():
        return "output dir is a symlink"
    read = _read_manifest(output_dir)
    if isinstance(read, str):
        return read
    manifest, manifest_bytes = read
    entries = _manifest_entries(manifest, task_id, track)
    if isinstance(entries, str):
        return entries
    root = output_dir.resolve()
    for name, size in entries:
        problem = _listed_file_problem(output_dir, root, name, size)
        if problem is not None:
            return problem
    total = sum(size for _, size in entries) + manifest_bytes
    if max_bytes is not None and total > max_bytes:
        return f"output is {total} bytes, cap is {max_bytes}"
    return _artifact_file_problem(output_dir, [name for name, _ in entries])


# --------------------------------------------------------------------------------------------------------------
# fixed track: tensor set


def _is_embedding(name: str) -> bool:
    return EMBEDDING_MARKER in name


def _is_quantised(name: str, shape: tuple[int, ...]) -> bool:
    return len(shape) == 2 and name.endswith(WEIGHT_SUFFIX) and not _is_embedding(name) and name != LM_HEAD


def _is_tied(base: TensorMap, config: dict, group_size: int) -> bool:
    """Port of _check_base (validator/evaluation/quant_structure.py:131-153); raises ValueError on a base the
    validator itself would refuse."""
    embeddings = [spec for name, spec in base.items() if _is_embedding(name)]
    if len(embeddings) != 1 or embeddings[0][1][0] != config["vocab_size"]:
        raise ValueError(f"expected one embedding with {config['vocab_size']} rows, got {embeddings}")
    tied = config.get("tie_word_embeddings")
    if tied is None:
        tied = LM_HEAD not in base
    if not tied and LM_HEAD not in base:
        raise ValueError(f"{LM_HEAD} missing although tie_word_embeddings={tied}")
    bad = [name for name, (_, shape) in base.items() if _is_quantised(name, shape) and shape[1] % group_size]
    if bad:
        raise ValueError(f"in_features not a multiple of group size {group_size}: {bad[:MAX_REPORTED]}")
    return bool(tied)


def packed_layout(out_features: int, in_features: int, weight_bits: int, group_size: int, symmetric: bool) -> TensorMap:
    """Tensors that replace one quantised weight, keyed by suffix (quant_structure.py:105-129)."""
    groups = in_features // group_size
    layout: TensorMap = {
        "weight_packed": ("I32", (out_features, math.ceil(in_features * weight_bits / PACK_WORD_BITS))),
        "weight_scale": (BF16, (out_features, groups)),
        "weight_shape": ("I64", (2,)),
    }
    if not symmetric:
        layout["weight_zero_point"] = ("I32", (math.ceil(out_features * weight_bits / PACK_WORD_BITS), groups))
    return layout


def expected_fixed_tensors(
    base_tensors: TensorMap, config: dict, weight_bits: int, group_size: int, symmetric: bool
) -> tuple[TensorMap, TensorMap]:
    """Port of expected_fixed_tensor_set (quant_structure.py:156-175). Returns (required, optional): tied bases may
    store an inert bf16 lm_head.weight at the embedding's shape, untied ones must."""
    tied = _is_tied(base_tensors, config, group_size)
    required: TensorMap = {}
    optional: TensorMap = {}
    embedding_shape = next(spec[1] for name, spec in base_tensors.items() if _is_embedding(name))
    for name, (_, shape) in base_tensors.items():
        if tied and name == LM_HEAD:
            optional[name] = (BF16, tuple(embedding_shape))
        elif not _is_quantised(name, shape):
            required[name] = (BF16, tuple(shape))
        else:
            prefix = name[: -len(WEIGHT_SUFFIX)]
            for suffix, spec in packed_layout(shape[0], shape[1], weight_bits, group_size, symmetric).items():
                required[f"{prefix}.{suffix}"] = spec
    return required, optional


def _listed(names: list[str]) -> str:
    more = len(names) - MAX_REPORTED
    return f"[{', '.join(names[:MAX_REPORTED])}{f', +{more} more' if more > 0 else ''}]"


def _described(spec: tuple[str, tuple[int, ...]]) -> str:
    return f"{spec[0]}{list(spec[1])}"


def check_fixed_tensors(actual: TensorMap, expected: tuple[TensorMap, TensorMap]) -> str | None:
    """Port of check_fixed_submission (quant_structure.py:183-199). `expected` is expected_fixed_tensors' result."""
    required, optional = expected
    allowed = {**optional, **required}
    norm = {name: (dtype, tuple(shape)) for name, (dtype, shape) in actual.items()}
    missing = sorted(required.keys() - norm.keys())
    extra = sorted(norm.keys() - allowed.keys())
    mismatched = sorted(name for name in allowed.keys() & norm.keys() if allowed[name] != norm[name])
    if not (missing or extra or mismatched):
        return None
    parts = []
    if missing:
        parts.append(f"missing {_listed(missing)}")
    if extra:
        parts.append(f"extra {_listed(extra)}")
    if mismatched:
        first = mismatched[0]
        parts.append(f"first mismatch {first} expected {_described(allowed[first])} got {_described(norm[first])}")
    return f"structural: {', '.join(parts)}"[:STRUCTURAL_MAX_CHARS]


# --------------------------------------------------------------------------------------------------------------
# fixed track: config


def _mismatch(where: str, actual: dict, expected: dict) -> str | None:
    for key, value in expected.items():
        if actual.get(key) != value:
            return f"{where}.{key} is {actual.get(key)!r}, expected {value!r}"
    return None


def _group_problem(name: str, group: object, weight_bits: int, group_size: int, symmetric: bool) -> str | None:
    if not isinstance(group, dict):
        return f"config_groups.{name} is not an object"
    where = f"config_groups.{name}"
    failure = _mismatch(where, group, {"targets": ["Linear"], "output_activations": None})
    if failure is not None:
        return failure
    if group.get("format") not in (None, "pack-quantized"):
        return f"{where}.format is {group['format']!r}, expected 'pack-quantized'"
    weights = group.get("weights")
    if not isinstance(weights, dict):
        return f"{where}.weights is missing"
    expected = {
        "type": "int",
        "strategy": "group",
        "num_bits": weight_bits,
        "group_size": group_size,
        "symmetric": symmetric,
        "actorder": None,
    }
    failure = _mismatch(f"{where}.weights", weights, expected)
    if failure is None and weights.get("scale_dtype") not in ACCEPTED_SCALE_DTYPES:
        failure = f"{where}.weights.scale_dtype is {weights['scale_dtype']!r}, expected 'torch.bfloat16'"
    if failure is not None:
        return failure
    if group.get("input_activations") is not None:
        return f"{where}.input_activations must be null for an A16 spec"
    return None


def check_quantization_config(config: object, weight_bits: int, group_size: int, symmetric: bool) -> str | None:
    """Port of quant_config_failure for a bf16-activation spec (quant_config_check.py:107-132)."""
    if not isinstance(config, dict):
        return "config.json is not a JSON object"
    quant = config.get("quantization_config")
    if not isinstance(quant, dict):
        return "config.json has no quantization_config"
    expected = {
        "quant_method": "compressed-tensors",
        "format": "pack-quantized",
        "ignore": ["lm_head"],
        "kv_cache_scheme": None,
    }
    failure = _mismatch("quantization_config", quant, expected)
    if failure is not None:
        return failure
    for extra in ("sparsity_config", "transform_config"):
        if quant.get(extra):
            return f"quantization_config.{extra} must be empty"
    groups = quant.get("config_groups")
    if not isinstance(groups, dict) or len(groups) != 1:
        return "quantization_config.config_groups must hold exactly one group"
    ((name, group),) = groups.items()
    return _group_problem(name, group, weight_bits, group_size, symmetric)


def _shown(value: object) -> str:
    text = repr(value)
    return text if len(text) <= DRIFT_VALUE_MAX_CHARS else text[: DRIFT_VALUE_MAX_CHARS - 3] + "..."


def check_config_drift(config: dict, base_config: dict, where: str = "config") -> str | None:
    """Port of config_drift_failure (quant_config_check.py:139-156): every key outside the five free ones, at every
    depth, must equal the input model's."""
    for key in sorted(set(config) | set(base_config)):
        if key in FREE_CONFIG_KEYS:
            continue
        path = f"{where}.{key}"
        if key not in base_config:
            return f"{path} is set ({_shown(config[key])}) but the input model has no {key}"
        if key not in config:
            return f"{path} is missing; the input model has {_shown(base_config[key])}"
        value, expected = config[key], base_config[key]
        if isinstance(value, dict) and isinstance(expected, dict):
            failure = check_config_drift(value, expected, path)
            if failure is not None:
                return failure
        elif value != expected:
            return f"{path} is {_shown(value)}, the input model has {_shown(expected)}"
    return None


# --------------------------------------------------------------------------------------------------------------
# freeform track: decoded output


def _read_header(path: Path) -> tuple[dict[str, tuple[str, list[int], int, int]], int]:
    """Parse a safetensors header like output_check.read_safetensors_header (output_check.py:62-98). Returns
    {name: (dtype, shape, begin, end)} and the data start. Raises ValueError when corrupt."""
    file_size = path.stat().st_size
    with path.open("rb") as handle:
        prefix = handle.read(HEADER_LENGTH_BYTES)
        if len(prefix) != HEADER_LENGTH_BYTES:
            raise ValueError("file shorter than header length prefix")
        (header_len,) = struct.unpack("<Q", prefix)
        if header_len > MAX_HEADER_BYTES:
            raise ValueError(f"header length {header_len} exceeds cap")
        data_start = HEADER_LENGTH_BYTES + header_len
        if data_start > file_size:
            raise ValueError("header length beyond file size")
        try:
            header = json.loads(handle.read(header_len))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"header is not JSON: {exc}") from exc
    if not isinstance(header, dict):
        raise ValueError("header is not a JSON object")
    tensors = {}
    for name, entry in header.items():
        if name == METADATA_KEY:
            continue
        try:
            dtype, shape = entry["dtype"], entry["shape"]
            begin, end = (int(x) for x in entry["data_offsets"])
            if (
                not isinstance(dtype, str)
                or not isinstance(shape, list)
                or not all(isinstance(d, int) and not isinstance(d, bool) for d in shape)
            ):
                raise TypeError("bad dtype or shape")
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"bad entry for {name}: {exc}") from exc
        if not 0 <= begin <= end or data_start + end > file_size:
            raise ValueError(f"offsets of {name} beyond file size")
        tensors[name] = (dtype, shape, begin, end)
    return tensors, data_start


def _layout_problem(tensors: dict, data_bytes: int) -> str | None:
    """Offsets start at 0, are contiguous, do not overlap and leave no trailing bytes (the safetensors loader is
    stricter than the validator's own check)."""
    cursor = 0
    for name, (_, _, begin, end) in sorted(tensors.items(), key=lambda item: (item[1][2], item[1][3])):
        if begin != cursor:
            return f"tensor {name} starts at {begin}, expected {cursor}: offsets must be contiguous from 0"
        cursor = end
    if cursor != data_bytes:
        return f"tensor data ends at {cursor} but the file holds {data_bytes} data bytes"
    return None


def _has_non_finite(path: Path, start: int, stop: int) -> bool:
    import numpy as np

    data = np.memmap(path, dtype=np.uint8, mode="r")
    for chunk_start in range(start, stop, CHUNK_BYTES):
        chunk = data[chunk_start : min(chunk_start + CHUNK_BYTES, stop)].view("<u2")
        if np.any((chunk & BF16_EXPONENT_MASK) == BF16_EXPONENT_MASK):
            return True
    return False


def _unexpected_entry(output_dir: Path) -> str | None:
    for entry in sorted(output_dir.iterdir()):
        if entry.is_symlink():
            return entry.name
        if not (entry.is_file() and (entry.suffix == SAFETENSORS_SUFFIX or entry.name == INDEX_NAME)):
            return entry.name
    return None


def _shard_name_problem(name: str) -> str | None:
    if "/" in name or "\\" in name or not name.endswith(SAFETENSORS_SUFFIX):
        return f"bad shard name {name}"
    return None


def check_decoded_output(output_dir: Path, base_tensors: dict[str, tuple[int, ...]]) -> str | None:
    """Port of check_decoded_output (trainer/quant_decode/output_check.py:178-207) plus the layout rules of the
    safetensors loader. `base_tensors` maps each base tensor name to its shape."""
    output_dir = Path(output_dir)
    try:
        return _check_decoded(output_dir, base_tensors)
    except OSError as exc:
        return f"unreadable output ({exc.strerror or exc})"


def _check_decoded(output_dir: Path, base_tensors: dict[str, tuple[int, ...]]) -> str | None:
    if not output_dir.is_dir():
        return "output directory missing"
    unexpected = _unexpected_entry(output_dir)
    if unexpected is not None:
        return f"unexpected file {unexpected}"
    files = sorted(p for p in output_dir.iterdir() if p.suffix == SAFETENSORS_SUFFIX)
    if not files:
        return "no safetensors output"
    parsed: list[tuple[Path, dict, int]] = []
    seen: set[str] = set()
    for file in files:
        problem = _shard_name_problem(file.name)
        if problem is not None:
            return problem
        try:
            tensors, data_start = _read_header(file)
        except ValueError as exc:
            return f"corrupt header in {file.name}: {exc}"
        for name in tensors:
            if name in seen:
                return f"tensor {name} appears in more than one file"
            seen.add(name)
        parsed.append((file, tensors, data_start))
    expected_names = set(base_tensors)
    missing, extra = sorted(expected_names - seen)[:MAX_REPORTED], sorted(seen - expected_names)[:MAX_REPORTED]
    if missing or extra:
        return f"tensor names differ from base model; missing {missing}, extra {extra}"
    return _content_problem(parsed, base_tensors) or _non_finite_problem(parsed)


def _content_problem(parsed: list[tuple[Path, dict, int]], base_tensors: dict[str, tuple[int, ...]]) -> str | None:
    for file, tensors, data_start in parsed:
        for name, (dtype, shape, _, _) in tensors.items():
            if dtype != BF16:
                return f"tensor {name} has dtype {dtype}, expected {BF16}"
            if tuple(shape) != tuple(base_tensors[name]):
                return f"tensor {name} has shape {shape}, expected {list(base_tensors[name])}"
        for name, (_, shape, begin, end) in tensors.items():
            expected_bytes = math.prod(shape) * BF16_BYTES
            if end - begin != expected_bytes:
                return f"tensor {name} has {end - begin} data bytes, expected {expected_bytes}"
        layout = _layout_problem(tensors, file.stat().st_size - data_start)
        if layout is not None:
            return f"{file.name}: {layout}"
    return None


def _non_finite_problem(parsed: list[tuple[Path, dict, int]]) -> str | None:
    for file, tensors, data_start in parsed:
        for name, (_, _, begin, end) in tensors.items():
            if _has_non_finite(file, data_start + begin, data_start + end):
                return f"tensor {name} has non-finite values"
    return None
