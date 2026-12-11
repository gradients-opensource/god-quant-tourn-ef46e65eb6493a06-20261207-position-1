"""Writer of the freeform artifact (one payload file, payload-NNNN.bin). The reader is decoder/decode.py; the layout
is described there.

The writer takes tensors in output order and three kinds of content: raw bf16 bits, an alias of another tensor, or
an integer matrix with separable dequantisation scales. Integer matrices are entropy coded with rANS under a
context model: each symbol's frequency table is picked by the sum of a per-row and a per-column magnitude level,
so rows and columns of very different spread do not share one table.

An E8 matrix (MatrixTensor.halves set) holds labels and one half flag per block of eight rows and column; its
point is label + 0.5 x half. Its symbols go in blocks of rows (multiples of eight) in this stream order: the half
flags of the block's stripes of eight rows, then the first seven labels of every stripe, then the eighth labels. A
label is coded with the table of its (context, coset); the eighth label of a stripe with that table restricted to
the parity the stripe needs (parity_tables, which the decoder computes the same way), so a block of eight labels
always has an even sum.

Chunks are independent rANS streams: the writer encodes them in parallel worker processes (forked, so the integer
matrices are shared rather than copied) and the decoder decodes them in parallel. Large raw tensors never pass
through the workers: their section sizes are known in advance, so the parent writes the header first and then copies
each raw tensor from its source array (or, for a whole read-only memory map, from its file) in bounded blocks.
"""

import json
import logging
import mmap
import multiprocessing
import struct
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures import wait as wait_futures
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import zstandard

from peras import threads
from peras.freeform.rans import SCALE_BITS, RansWriter, entropy_bits, normalise_frequencies, pick_lanes

MAGIC = b"PRS1"
PALETTE_SIZE = 256
RAW_SECTION_MIN_VALUES = 1 << 19  # raw tensors at least this large skip zstd and live in the raw section
MAX_ALPHABET = 4096
MAX_CONTEXTS = 32
SYMBOLS_PER_TABLE_ENTRY = 128  # contexts are merged until the tables hold at most one entry per this many symbols
DENSE_SPAN_LIMIT = 1 << 22  # value spans up to this are counted with bincount, wider ones with np.unique
LEVEL_FLOOR = -12  # half-octaves: mean magnitudes below 2**-6 share the lowest level
LEVEL_CEILING = 20
BLOCK_ELEMENTS = 1 << 23
ZSTD_LEVEL = 19
CHUNK_SYMBOLS = 500_000_000  # about 30-60 s of decoding per chunk and process; the decoder runs up to 16 at once
MAX_WORKERS = 16
SECTION_KEYS = ("small", "states", "words", "raw")
COPY_BLOCK_BYTES = 1 << 24

logger = logging.getLogger("peras")

_FORKED_CHUNKS: list[list] = []


@dataclass
class RawTensor:
    name: str
    shape: list[int]
    bits: np.ndarray  # uint16 bf16 bit patterns, any shape with prod(shape) values; may be a read-only memory map


@dataclass
class AliasTensor:
    name: str
    shape: list[int]
    of: str


@dataclass
class ServedScales:
    """Row and column steps stored as they are: float16 mantissas times one power of two per vector (the trained
    steps of peras.freeform.steptrain.served_steps). row_scale equals row_mantissas.astype(float32) x
    float32(2^row_exponent) bit for bit, the same for the columns."""

    row_exponent: int
    row_mantissas: np.ndarray  # float16 [rows]
    column_exponent: int
    column_mantissas: np.ndarray  # float16 [columns]


def served_values(mantissas: np.ndarray, exponent: int) -> np.ndarray:
    """The float32 steps of a served vector (decoder/decode.py does the same arithmetic)."""
    return np.asarray(mantissas, dtype=np.float16).astype(np.float32) * np.float32(2.0**exponent)


@dataclass
class MatrixTensor:
    """W[i, j] = row_scale[i] * q[i, j] * column_scale[j]; the scales are stored through 256-entry palettes, or as
    they are (served) when they were trained."""

    name: str
    shape: list[int]
    q: np.ndarray  # integer matrix [rows, columns]
    row_scale: np.ndarray  # float32 [rows], already snapped to its palette
    column_scale: np.ndarray  # float32 [columns], already snapped to its palette
    row_palette: np.ndarray  # float32 [256]
    row_index: np.ndarray  # uint8 [rows]
    column_palette: np.ndarray
    column_index: np.ndarray
    halves: np.ndarray | None = None  # bool [rows / 8, columns]: E8 labels in q, point = q + 0.5 x half
    served: ServedScales | None = None  # the scales stored as float16 mantissas (palettes and indices unused)


@dataclass
class PayloadReport:
    total_bytes: int
    coded_symbols: int
    entropy_bytes: float
    sections: dict[str, int] = field(default_factory=dict)
    per_tensor_bits: dict[str, float] = field(default_factory=dict)


def snap_to_palette(values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Log-spaced 256-entry palette for positive `values`: (snapped float32 values, palette, uint8 index)."""
    values = np.asarray(values, dtype=np.float64)
    if not np.all(np.isfinite(values)) or np.any(values <= 0):
        raise ValueError("scales must be finite and positive")
    low, high = float(np.log(values.min())), float(np.log(values.max()))
    step = (high - low) / (PALETTE_SIZE - 1)
    palette = np.exp(low + step * np.arange(PALETTE_SIZE)).astype(np.float32)
    index = (
        np.zeros(len(values), dtype=np.uint8) if step == 0 else np.rint((np.log(values) - low) / step).astype(np.uint8)
    )
    return palette[index], palette, index


def magnitude_levels(q: np.ndarray) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Row and column magnitude levels in half-octaves, and the (t0, contexts) that bin their sum.

    The mean |q| of entry (i, j) is modelled as row_mean[i] * column_mean[j] / overall_mean."""
    rows, columns = q.shape
    row_sum = np.zeros(rows, dtype=np.float64)
    column_sum = np.zeros(columns, dtype=np.float64)
    block_rows = max(1, BLOCK_ELEMENTS // columns)
    for start in range(0, rows, block_rows):
        magnitude = np.abs(q[start : start + block_rows].astype(np.int32))
        row_sum[start : start + block_rows] = magnitude.sum(axis=1, dtype=np.float64)
        column_sum += magnitude.sum(axis=0, dtype=np.float64)
    overall = max(float(row_sum.sum()) / (rows * columns), 1e-30)
    row_mean = row_sum / columns
    column_ratio = (column_sum / rows) / overall

    def level(mean: np.ndarray) -> np.ndarray:
        halves = np.rint(2.0 * np.log2(np.maximum(mean, 1e-30)))
        return (np.clip(halves, LEVEL_FLOOR, LEVEL_CEILING) - LEVEL_FLOOR).astype(np.uint8)

    row_level, column_level = level(row_mean), level(column_ratio)
    high = int(row_level.max()) + int(column_level.max())
    # With more levels than tables, the smallest magnitudes (mostly zeros) share the lowest table.
    low = max(int(row_level.min()) + int(column_level.min()), high - MAX_CONTEXTS + 1)
    return row_level, column_level, low, high - low + 1


def context_block(row_level: np.ndarray, column_level: np.ndarray, t0: int, contexts: int) -> np.ndarray:
    """Context index of every entry of a row block, flattened row-major (the decoder computes the same)."""
    context = row_level.astype(np.int16)[:, None] + (column_level.astype(np.int16) - t0)[None, :]
    np.clip(context, 0, contexts - 1, out=context)
    return context.ravel()


@dataclass
class _CodedMatrix:
    """Everything the stream writer needs for one matrix, computed in a forward pass."""

    tensor: MatrixTensor
    row_level: np.ndarray
    column_level: np.ndarray
    t0: int
    contexts: int
    low: int
    alphabet: int
    frequencies: np.ndarray  # uint32 [contexts, alphabet]; E8: every table of the stream, see stream_tables
    escapes: np.ndarray  # int32, stream order
    bits: float
    has_escapes: bool = False

    @property
    def symbols(self) -> int:
        rows, columns = int(self.tensor.q.shape[0]), int(self.tensor.q.shape[1])
        flags = 0 if self.tensor.halves is None else (rows // E8_ROWS) * columns
        return rows * columns + flags

    def block_rows(self) -> int:
        return block_rows_of(self.tensor)

    def entries(self, start: int, stop: int) -> np.ndarray:
        """Flattened-table index (table * width + symbol) of the stream symbols of rows [start, stop)."""
        if self.tensor.halves is not None:
            return _e8_entries(self, start, stop)[0]
        block = self.tensor.q[start:stop].astype(np.int32).ravel() - self.low
        escape = self.alphabet - 1
        if len(self.escapes):
            block[(block < 0) | (block >= escape)] = escape
        context = context_block(self.row_level[start:stop], self.column_level, self.t0, self.contexts)
        return context.astype(np.uint32) * np.uint32(self.alphabet) + block.astype(np.uint32)


E8_ROWS = 8


def block_rows_of(tensor: MatrixTensor) -> int:
    """Rows per stream block: BLOCK_ELEMENTS worth, a multiple of eight for an E8 matrix (the decoder uses the same)."""
    columns = int(tensor.q.shape[1])
    if tensor.halves is None:
        return max(1, BLOCK_ELEMENTS // columns)
    return max(E8_ROWS, (BLOCK_ELEMENTS // columns) // E8_ROWS * E8_ROWS)


def parity_tables(full: np.ndarray, low: int, has_escapes: bool, scale_bits: int) -> np.ndarray:
    """For every table row of `full` [tables, width] the two tables restricted to the labels of even and of odd
    parity (label = symbol + low; the escape symbol, the last of the alphabet, stays in both), renormalised with
    normalise_frequencies: [2 x tables, width], row 2t + p. decoder/decode.py parity_tables is the same arithmetic."""
    tables, width = full.shape
    parity = (np.arange(width, dtype=np.int64) + low) & 1
    out = np.zeros((2 * tables, width), dtype=np.uint32)
    for table in range(tables):
        for wanted in (0, 1):
            keep = parity == wanted
            if has_escapes:
                keep[-1] = True
            out[2 * table + wanted] = normalise_frequencies(np.where(keep, full[table], 0), scale_bits)
    return out


def _e8_layout(matrix: "_CodedMatrix") -> tuple[int, int]:
    """(tables, width): the label tables (two per context) and the table width of an E8 matrix's stream."""
    return 2 * matrix.contexts, max(matrix.alphabet, 2)


def _e8_entries(matrix: "_CodedMatrix", start: int, stop: int) -> tuple[np.ndarray, np.ndarray]:
    """Stream entries of the E8 rows [start, stop) (start and stop multiples of eight) and the escaped labels in
    stream order: the half flags (stripe, column), the first seven labels (stripe, row, column), the eighth
    labels (stripe, column). Flags use the table after the label and parity tables."""
    tensor = matrix.tensor
    tables, width = _e8_layout(matrix)
    columns = int(tensor.q.shape[1])
    stripes = (stop - start) // E8_ROWS
    halves = tensor.halves[start // E8_ROWS : stop // E8_ROWS].astype(np.int64)  # [stripes, columns]
    labels = tensor.q[start:stop].astype(np.int64).reshape(stripes, E8_ROWS, columns)
    context = context_block(matrix.row_level[start:stop], matrix.column_level, matrix.t0, matrix.contexts)
    key = context.reshape(stripes, E8_ROWS, columns).astype(np.int64) * 2 + halves[:, None, :]
    symbol = labels - matrix.low
    escape = matrix.alphabet - 1
    outside = np.zeros(symbol.shape, dtype=bool)
    if matrix.has_escapes:
        outside = (symbol < 0) | (symbol >= escape)
        symbol = np.where(outside, escape, symbol)
    need = labels[:, : E8_ROWS - 1].sum(axis=1) & 1  # [stripes, columns]
    flags = 3 * tables * width + halves.ravel()
    first = key[:, : E8_ROWS - 1].ravel() * width + symbol[:, : E8_ROWS - 1].ravel()
    last = (tables + key[:, E8_ROWS - 1] * 2 + need).ravel() * width + symbol[:, E8_ROWS - 1].ravel()
    escaped = np.concatenate(
        [labels[:, : E8_ROWS - 1][outside[:, : E8_ROWS - 1]], labels[:, E8_ROWS - 1][outside[:, E8_ROWS - 1]]]
    )
    return np.concatenate([flags, first, last]).astype(np.uint32), escaped.astype("<i4")


def _value_counts(q: np.ndarray, block_rows: int) -> tuple[np.ndarray, np.ndarray]:
    """The distinct values of q (sorted, int64) and how often each occurs, in bounded memory for any value span."""
    low_value, high_value = int(q.min()), int(q.max())
    span = high_value - low_value + 1
    blocks = range(0, q.shape[0], block_rows)
    if span <= DENSE_SPAN_LIMIT:
        dense = np.zeros(span, dtype=np.int64)
        for start in blocks:
            dense += np.bincount(q[start : start + block_rows].astype(np.int64).ravel() - low_value, minlength=span)
        present = np.flatnonzero(dense)
        return present + low_value, dense[present]
    parts = [np.unique(q[start : start + block_rows].astype(np.int64), return_counts=True) for start in blocks]
    values, inverse = np.unique(np.concatenate([v for v, _ in parts]), return_inverse=True)
    counts = np.bincount(inverse, weights=np.concatenate([c for _, c in parts]), minlength=len(values))
    return values, counts.astype(np.int64)


def _symbol_range(values: np.ndarray, counts: np.ndarray, scale_bits: int) -> tuple[int, int]:
    """The [low, high] value range coded directly; values outside it are escapes.

    The range spans the values that reach the frequency threshold, at most max_alphabet - 1 wide around the most
    frequent value; when no value reaches the threshold it is that window around the most frequent value."""
    max_alphabet = min(MAX_ALPHABET, 1 << scale_bits)
    threshold = max(1, int(counts.sum()) >> (scale_bits + 2))
    common = values[counts >= threshold]
    centre = int(values[int(np.argmax(counts))])
    half = (max_alphabet - 2) // 2
    window = max(int(values[0]), centre - half), min(int(values[-1]), centre + half)
    if common.size == 0:
        return window
    low, high = int(common[0]), int(common[-1])
    if high - low + 1 > max_alphabet - 1:
        return max(low, window[0]), min(high, window[1])
    return low, high


def _cap_contexts(t0: int, contexts: int, symbols: int, alphabet: int) -> tuple[int, int]:
    """(t0, contexts) with at most one table entry per SYMBOLS_PER_TABLE_ENTRY symbols (never fewer than one table);
    the lowest magnitude levels are merged first."""
    cap = max(1, symbols // (SYMBOLS_PER_TABLE_ENTRY * alphabet))
    if contexts <= cap:
        return t0, contexts
    return t0 + contexts - cap, cap


def _model_e8(tensor: MatrixTensor, scale_bits: int) -> _CodedMatrix:
    """The coding model of an E8 matrix: label alphabet and escapes as for integer codes, the magnitude levels of
    the labels, contexts capped with two tables (one per coset) per context, label tables counted over all eight
    labels of every block, their parity tables, and the half-flag table; frequencies holds every table of the stream
    in stream order: [labels (2 K) | parity (4 K) | flags (1)] x width."""
    q = tensor.q
    rows, columns = q.shape
    if rows % E8_ROWS or tensor.halves is None or tensor.halves.shape != (rows // E8_ROWS, columns):
        raise ValueError(f"{tensor.name}: E8 labels {q.shape} do not match their halves")
    step = block_rows_of(tensor)
    values, counts = _value_counts(q, step)
    low, high = _symbol_range(values, counts, scale_bits)
    has_escapes = low > int(values[0]) or high < int(values[-1])
    alphabet = high - low + 1 + (1 if has_escapes else 0)
    row_level, column_level, t0, contexts = magnitude_levels(q)
    t0, contexts = _cap_contexts(t0, contexts, rows * columns, 2 * alphabet)
    matrix = _CodedMatrix(
        tensor, row_level, column_level, t0, contexts, low, alphabet, np.zeros(0), np.zeros(0), 0.0, has_escapes
    )
    tables, width = _e8_layout(matrix)
    stream_tables = 3 * tables + 1
    used = np.zeros(stream_tables * width, dtype=np.int64)
    escapes = []
    for start in range(0, rows, step):
        entries, escaped = _e8_entries(matrix, start, min(rows, start + step))
        used += np.bincount(entries.astype(np.int64), minlength=stream_tables * width)
        escapes.append(escaped)
    used = used.reshape(stream_tables, width)
    # every label of a (context, coset) counts in its table, the eighth ones included
    full_counts = used[:tables].copy()
    parity_rows = used[tables : 3 * tables].reshape(tables, 2, width).sum(axis=1)
    full_counts += parity_rows
    full = np.stack([normalise_frequencies(full_counts[row], scale_bits) for row in range(tables)])
    restricted = parity_tables(full, low, has_escapes, scale_bits)
    flag = normalise_frequencies(used[3 * tables], scale_bits)
    frequencies = np.concatenate([full, restricted, flag[None, :]]).astype(np.uint32)
    bits = sum(entropy_bits(used[row], frequencies[row], scale_bits) for row in range(stream_tables))
    matrix.frequencies = frequencies
    matrix.escapes = np.concatenate(escapes).astype("<i4") if escapes else np.zeros(0, dtype="<i4")
    matrix.bits = bits
    return matrix


def _model_matrix(tensor: MatrixTensor, scale_bits: int) -> _CodedMatrix:
    if tensor.halves is not None:
        return _model_e8(tensor, scale_bits)
    q = tensor.q
    rows, columns = q.shape
    block_rows = max(1, BLOCK_ELEMENTS // columns)
    values, counts = _value_counts(q, block_rows)
    low, high = _symbol_range(values, counts, scale_bits)
    has_escapes = low > int(values[0]) or high < int(values[-1])
    alphabet = high - low + 1 + (1 if has_escapes else 0)
    row_level, column_level, t0, contexts = magnitude_levels(q)
    t0, contexts = _cap_contexts(t0, contexts, rows * columns, alphabet)

    table = np.zeros(contexts * alphabet, dtype=np.int64)
    escapes = []
    for start in range(0, rows, block_rows):
        block = q[start : start + block_rows].astype(np.int32).ravel()
        symbol = block - low
        if has_escapes:
            outside = (symbol < 0) | (symbol >= alphabet - 1)
            escapes.append(block[outside])
            symbol[outside] = alphabet - 1
        context = context_block(row_level[start : start + block_rows], column_level, t0, contexts)
        table += np.bincount(context.astype(np.int64) * alphabet + symbol, minlength=contexts * alphabet)
    table = table.reshape(contexts, alphabet)
    frequencies = np.stack([normalise_frequencies(table[context], scale_bits) for context in range(contexts)])
    bits = sum(entropy_bits(table[context], frequencies[context], scale_bits) for context in range(contexts))
    escape_values = np.concatenate(escapes).astype("<i4") if escapes else np.zeros(0, dtype="<i4")
    return _CodedMatrix(
        tensor, row_level, column_level, t0, contexts, low, alphabet, frequencies, escape_values, bits, has_escapes
    )


def coded_bits(tensor: MatrixTensor, scale_bits: int = SCALE_BITS) -> float:
    """Entropy-coded size of one matrix in bits (stream only, side information excluded)."""
    coded = _model_matrix(tensor, scale_bits)
    return coded.bits + 32.0 * len(coded.escapes)


def _plan_chunks(tensors: list, chunk_symbols: int) -> list[list]:
    """Consecutive tensors per chunk; an alias always travels with its target."""
    sizes = {t.name: (t.q.size if isinstance(t, MatrixTensor) else 0) for t in tensors}
    chunks: list[list] = [[]]
    home: dict[str, int] = {}
    budget = 0
    for tensor in tensors:
        if isinstance(tensor, AliasTensor):
            chunks[home[tensor.of]].append(tensor)
            continue
        if chunks[-1] and budget + sizes[tensor.name] > chunk_symbols and budget > 0:
            chunks.append([])
            budget = 0
        chunks[-1].append(tensor)
        home[tensor.name] = len(chunks) - 1
        budget += sizes[tensor.name]
    return [chunk for chunk in chunks if chunk]


def parallel_workers(chunks: int) -> int:
    """Processes for `chunks` independent streams: the usable CPUs (the affinity mask capped by the cgroup quota,
    threads.cpu_count), at most one per chunk and MAX_WORKERS (the decoder's own cap)."""
    return max(1, min(threads.cpu_count(), chunks, MAX_WORKERS))


def _in_raw_section(tensor: RawTensor) -> bool:
    """True when the raw tensor is stored uncompressed in its chunk's raw section rather than in the small blob."""
    return int(np.prod(tensor.shape, dtype=np.int64)) >= RAW_SECTION_MIN_VALUES


def _encode_chunk(tensors: list, scale_bits: int, max_lanes: int) -> tuple[dict, list[bytes], PayloadReport]:
    """Encode one chunk: its header entry, its small, states and words sections, and its share of the report.

    The raw section is only sized here (report.sections["raw"]); write_payload copies it from the source arrays."""
    report = PayloadReport(total_bytes=0, coded_symbols=0, entropy_bytes=0.0)
    compressor = zstandard.ZstdCompressor(level=ZSTD_LEVEL)
    alias_targets = {t.of for t in tensors if isinstance(t, AliasTensor)}
    coded = {t.name: _model_matrix(t, scale_bits) for t in tensors if isinstance(t, MatrixTensor)}
    total_symbols = sum(c.symbols for c in coded.values())
    lanes = pick_lanes(total_symbols, max_lanes)

    writer = RansWriter(total_symbols, lanes, scale_bits)
    for tensor in reversed(tensors):
        if not isinstance(tensor, MatrixTensor):
            continue
        matrix = coded[tensor.name]
        rows, columns = tensor.q.shape
        flat_frequencies = matrix.frequencies.ravel()
        flat_starts = (np.cumsum(matrix.frequencies, axis=1, dtype=np.uint64) - matrix.frequencies).ravel()
        block_rows = matrix.block_rows()
        block_starts = list(range(0, rows, block_rows))
        for start in reversed(block_starts):
            writer.push_block(matrix.entries(start, min(rows, start + block_rows)), flat_frequencies, flat_starts)
    states, words = writer.finish()

    small_parts: list[bytes] = []
    raw_bytes = 0
    described = []
    for tensor in tensors:
        entry = {"n": tensor.name, "s": [int(d) for d in tensor.shape]}
        if tensor.name in alias_targets:
            entry["keep"] = 1
        if isinstance(tensor, AliasTensor):
            entry.update(k="a", of=tensor.of)
        elif isinstance(tensor, RawTensor):
            count = int(np.prod(tensor.shape, dtype=np.int64))
            if tensor.bits.size != count:
                raise ValueError(f"{tensor.name}: {tensor.bits.size} values for shape {tensor.shape}")
            if _in_raw_section(tensor):
                entry["k"] = "R"
                raw_bytes += 2 * count
            else:
                entry["k"] = "r"
                small_parts.append(np.ascontiguousarray(tensor.bits, dtype="<u2").tobytes())
            report.per_tensor_bits[tensor.name] = 16.0 * count
        else:
            matrix = coded[tensor.name]
            e8 = tensor.halves is not None
            entry.update(k="e" if e8 else "q", lo=matrix.low, A=matrix.alphabet, K=matrix.contexts, t0=matrix.t0)
            if e8:
                entry["b"] = matrix.block_rows()  # the stream order of an E8 matrix depends on its blocks of rows
            if len(matrix.escapes):
                entry["e"] = int(len(matrix.escapes))
            if e8:
                # the label tables and the two flag frequencies; the parity tables are derived by the decoder
                tables, _ = _e8_layout(matrix)
                stored = [
                    matrix.frequencies[:tables].astype("<u2").tobytes(),
                    matrix.frequencies[3 * tables, :2].astype("<u2").tobytes(),
                ]
            else:
                stored = [matrix.frequencies.astype("<u2").tobytes()]
            small_parts += [
                *_scale_parts(tensor, entry),
                matrix.row_level.tobytes(),
                matrix.column_level.tobytes(),
                *stored,
                matrix.escapes.tobytes(),
            ]
            report.per_tensor_bits[tensor.name] = matrix.bits + 32.0 * len(matrix.escapes)
            report.entropy_bytes += matrix.bits / 8.0
        described.append(entry)

    small_raw = b"".join(small_parts)
    sections = [compressor.compress(small_raw), states.tobytes(), words.tobytes()]
    report.coded_symbols += total_symbols
    for key, blob in zip(SECTION_KEYS, sections):
        report.sections[key] = report.sections.get(key, 0) + len(blob)
    report.sections["raw"] = report.sections.get("raw", 0) + raw_bytes
    return {"t": described, "sl": len(small_raw)}, sections, report


def _scale_parts(tensor: MatrixTensor, entry: dict) -> list[bytes]:
    """The stored scales of a matrix: the two palettes with their indices, or, when served, the exponents and float16
    mantissas (entry gets st=1); the served values must be the matrix's scales bit for bit."""
    served = tensor.served
    if served is None:
        return [
            np.asarray(tensor.row_palette, dtype="<f4").tobytes(),
            np.asarray(tensor.row_index, dtype=np.uint8).tobytes(),
            np.asarray(tensor.column_palette, dtype="<f4").tobytes(),
            np.asarray(tensor.column_index, dtype=np.uint8).tobytes(),
        ]
    rows, columns = tensor.q.shape
    row = served_values(served.row_mantissas, served.row_exponent)
    column = served_values(served.column_mantissas, served.column_exponent)
    if row.shape != (rows,) or column.shape != (columns,):
        raise ValueError(
            f"{tensor.name}: served scales of {row.shape} and {column.shape} for a {rows} x {columns} matrix"
        )
    same = np.array_equal(row.view(np.uint32), np.asarray(tensor.row_scale, dtype=np.float32).view(np.uint32))
    same &= np.array_equal(column.view(np.uint32), np.asarray(tensor.column_scale, dtype=np.float32).view(np.uint32))
    if not same:
        raise ValueError(f"{tensor.name}: the served scales are not the matrix's scales")
    entry["st"] = 1
    return [
        np.asarray([served.row_exponent], dtype="<i4").tobytes(),
        np.asarray(served.row_mantissas, dtype="<f2").tobytes(),
        np.asarray([served.column_exponent], dtype="<i4").tobytes(),
        np.asarray(served.column_mantissas, dtype="<f2").tobytes(),
    ]


def _encode_forked_chunk(index: int, scale_bits: int, max_lanes: int) -> tuple[dict, list[bytes], PayloadReport]:
    """Worker entry: encode chunk `index` of the chunks the parent held when it forked."""
    return _encode_chunk(_FORKED_CHUNKS[index], scale_bits, max_lanes)


def _encode_parallel(chunks: list[list], scale_bits: int, max_lanes: int, workers: int, timeout: float | None):
    """Encode the chunks in forked worker processes; raises when a worker fails or the timeout passes."""
    global _FORKED_CHUNKS
    _FORKED_CHUNKS = chunks
    executor = ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("fork"))
    try:
        futures = [executor.submit(_encode_forked_chunk, i, scale_bits, max_lanes) for i in range(len(chunks))]
        _, pending = wait_futures(futures, timeout=timeout)
        if pending:
            raise TimeoutError(f"{len(pending)} of {len(chunks)} chunks not encoded within {timeout:.0f} s")
        return [future.result() for future in futures]
    except BaseException:
        for process in list(getattr(executor, "_processes", {}).values()):
            process.kill()
        raise
    finally:
        executor.shutdown(wait=False, cancel_futures=True)
        _FORKED_CHUNKS = []


def _encode_chunks(chunks: list[list], scale_bits: int, max_lanes: int, workers: int, timeout: float | None):
    """Every chunk's (header entry, sections, report), in parallel where several chunks carry coded symbols."""
    coded = sum(1 for chunk in chunks if any(isinstance(t, MatrixTensor) for t in chunk))
    workers = min(workers, coded)
    if workers > 1 and "fork" in multiprocessing.get_all_start_methods():
        try:
            return _encode_parallel(chunks, scale_bits, max_lanes, workers, timeout)
        except TimeoutError:
            raise
        except Exception as exc:
            logger.warning("parallel encoding failed (%s: %s): encoding the chunks one by one", type(exc).__name__, exc)
    return [_encode_chunk(chunk, scale_bits, max_lanes) for chunk in chunks]


def _merge_report(total: PayloadReport, part: PayloadReport) -> None:
    total.coded_symbols += part.coded_symbols
    total.entropy_bytes += part.entropy_bytes
    total.per_tensor_bits.update(part.per_tensor_bits)
    for key, size in part.sections.items():
        total.sections[key] = total.sections.get(key, 0) + size


def _mapped_file(bits: np.ndarray) -> tuple[str, int] | None:
    """(file, byte offset) when bits is a whole read-only little-endian uint16 memory map of a file, else None."""
    if not isinstance(bits, np.memmap) or bits.mode != "r" or bits.filename is None or bits.offset is None:
        return None
    if bits.dtype != np.dtype("<u2") or not bits.flags.c_contiguous:
        return None
    mapping = getattr(bits, "_mmap", None)
    try:
        mapped = len(mapping) if mapping is not None else -1
    except (TypeError, ValueError):
        return None
    if mapped != bits.offset % mmap.ALLOCATIONGRANULARITY + bits.nbytes:
        return None
    return bits.filename, int(bits.offset)


def _copy_from_file(handle, source: str, offset: int, length: int) -> None:
    """Append `length` bytes of `source` from `offset` to handle through one reusable block buffer."""
    buffer = memoryview(bytearray(min(COPY_BLOCK_BYTES, max(length, 1))))
    with open(source, "rb", buffering=0) as reader:
        reader.seek(offset)
        left = length
        while left:
            got = reader.readinto(buffer[: min(left, len(buffer))])
            if not got:
                raise ValueError(f"{source}: ends before the {length} bytes at offset {offset}")
            handle.write(buffer[:got])
            left -= got


def _write_raw(handle, tensor: RawTensor) -> None:
    """Append the tensor's bf16 bits to handle in blocks of at most COPY_BLOCK_BYTES (one leading-axis slice when
    a single slice is larger), never as one copy of the whole tensor."""
    bits = tensor.bits
    source = _mapped_file(bits)
    if source is not None:
        _copy_from_file(handle, source[0], source[1], bits.nbytes)
        return
    if bits.ndim == 0:
        bits = bits.reshape(1)
    per_slice = max(1, bits.size // max(1, bits.shape[0]))
    step = max(1, COPY_BLOCK_BYTES // (2 * per_slice))
    for start in range(0, bits.shape[0], step):
        block = np.ascontiguousarray(bits[start : start + step], dtype="<u2")
        handle.write(memoryview(block).cast("B"))


def write_payload(
    tensors: list,
    path: Path,
    scale_bits: int = SCALE_BITS,
    max_lanes: int = 1 << 15,
    chunk_symbols: int = CHUNK_SYMBOLS,
    workers: int | None = None,
    timeout: float | None = None,
) -> PayloadReport:
    """Write the payload file for `tensors` (RawTensor / AliasTensor / MatrixTensor, in output order).

    workers: encoder processes (default parallel_workers of the chunk count); timeout: seconds the parallel encoding
    may take before it is abandoned with TimeoutError (default unlimited). Large raw tensors are copied from their
    arrays straight into the file, so memory stays bounded by the coded sections and one copy block."""
    if scale_bits > 15:
        raise ValueError("scale_bits above 15 does not fit 16-bit frequency tables")
    chunks = _plan_chunks(tensors, chunk_symbols)
    workers = parallel_workers(len(chunks)) if workers is None else max(1, int(workers))
    report = PayloadReport(total_bytes=0, coded_symbols=0, entropy_bytes=0.0)
    chunk_headers, encoded_chunks = [], _encode_chunks(chunks, scale_bits, max_lanes, workers, timeout)
    offset = 0
    for chunk_header, sections, part in encoded_chunks:
        _merge_report(report, part)
        for key, size in zip(SECTION_KEYS, [len(blob) for blob in sections] + [part.sections["raw"]]):
            chunk_header[key] = [offset, size]
            offset += size
        chunk_headers.append(chunk_header)
    header = {"v": 1, "S": scale_bits, "c": chunk_headers}
    encoded = zstandard.ZstdCompressor(level=ZSTD_LEVEL).compress(json.dumps(header, separators=(",", ":")).encode())
    with open(path, "wb") as handle:
        handle.write(MAGIC + struct.pack("<I", len(encoded)) + encoded)
        for chunk, (_, sections, _) in zip(chunks, encoded_chunks):
            for blob in sections:
                handle.write(blob)
            for tensor in chunk:
                if isinstance(tensor, RawTensor) and _in_raw_section(tensor):
                    _write_raw(handle, tensor)
        written = handle.tell()
    if written != 8 + len(encoded) + offset:
        raise ValueError(f"{path}: wrote {written} bytes, the header describes {8 + len(encoded) + offset}")
    report.sections["header"] = 8 + len(encoded)
    report.total_bytes = written
    return report
