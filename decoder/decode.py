"""Freeform decoder: the payload file the manifest in /artifact names (payload-NNNN.bin) -> bf16 safetensors shards
in /output.

Everything is rebuilt from the artifact bytes alone. Entropy decoding is integer-only and the weights are exact
IEEE float32 products rounded to bf16 with integer arithmetic, so every run on every CPU writes identical shards.

Scales of a matrix: two 256-entry float32 palettes with a uint8 index per row and column, or, when the entry has
st, an int32 exponent and float16 mantissas per vector (scale = mantissa x 2^exponent in float32).

Container (little-endian): b"PRS1", u32 header length, zstd(JSON header), then the data area. The header lists
chunks; a chunk is one independent rANS stream and becomes one output shard. Tensor kinds inside a chunk:
  r  raw bf16 bits kept in the chunk's zstd "small" blob
  R  raw bf16 bits kept uncompressed in the chunk's "raw" section
  a  alias of an earlier tensor of the same chunk
  q  integer matrix Q with W[i, j] = row_scale[i] * Q[i, j] * column_scale[j]. Each symbol is coded with the
     frequency table of its context, clip(row_context[i] + column_context[j] - t0, 0, K - 1).
  e  E8 matrix: Q[i, j] = label[i, j] + half[i // 8, j] / 2, the eight labels of a stripe of rows 8s..8s+7 in one
     column summing to an even number. Per block of rows (a multiple of eight): the half flags (stripe, column),
     the first seven labels of every stripe (table of (context, half)), then the eighth labels (that table
     restricted to the parity the seven others need, parity_tables).
"""

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

import json
import struct
import subprocess
import sys

import numpy as np
import zstandard

MAGIC = b"PRS1"
RANS_LOW = 1 << 16
BLOCK_ELEMENTS = 1 << 23


def bf16_bits(values):
    """float32 array -> bf16 bit patterns (uint16), round to nearest even."""
    bits = np.ascontiguousarray(values, dtype=np.float32).view(np.uint32)
    return ((bits + np.uint32(0x7FFF) + ((bits >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)).astype("<u2")


def payload_path(artifact):
    """The one file the manifest lists; without a manifest, the only *.bin file of the artifact."""
    manifest = os.path.join(artifact, "quant_manifest.json")
    if os.path.exists(manifest):
        with open(manifest) as handle:
            names = [entry["name"] for entry in json.load(handle)["files"]]
    else:
        names = sorted(name for name in os.listdir(artifact) if name.endswith(".bin"))
    if len(names) != 1:
        raise ValueError(f"expected one payload file, found {names}")
    return os.path.join(artifact, names[0])


def read_header(path):
    with open(path, "rb") as handle:
        magic, length = struct.unpack("<4sI", handle.read(8))
        if magic != MAGIC:
            raise ValueError("payload: bad magic")
        header = json.loads(zstandard.ZstdDecompressor().decompress(handle.read(length), max_output_size=1 << 28))
    return header, 8 + length


class Cursor:
    """Sequential typed reads over a bytes object."""

    def __init__(self, buffer):
        self.buffer = buffer
        self.position = 0

    def take(self, dtype, count):
        array = np.frombuffer(self.buffer, dtype=dtype, count=count, offset=self.position)
        self.position += array.nbytes
        return array


class RansReader:
    """Interleaved rANS decoder: `lanes` 32-bit states share one stream of 16-bit words."""

    def __init__(self, states, words, scale_bits):
        self.states = states.astype(np.uint32)
        self.words = words
        self.scale_bits = scale_bits
        self.mask = (1 << scale_bits) - 1
        self.position = 0
        self.word_position = 0

    def set_tables(self, frequencies):
        """Per-slot lookup tables from a [contexts, alphabet] frequency array; every row sums to 2**scale_bits."""
        scale = self.mask + 1
        contexts, alphabet = frequencies.shape
        symbol_ids = np.arange(alphabet, dtype=np.uint16)
        slots = np.arange(scale, dtype=np.uint32)
        self.slot_symbol = np.empty(contexts * scale, dtype=np.uint16)
        self.slot_frequency = np.empty(contexts * scale, dtype=np.uint32)
        self.slot_offset = np.empty(contexts * scale, dtype=np.uint32)
        for context in range(contexts):
            row = frequencies[context].astype(np.uint32)
            if int(row.sum()) != scale:
                raise ValueError("frequency table does not sum to the rANS scale")
            starts = np.concatenate(([0], np.cumsum(row)[:-1])).astype(np.uint32)
            symbols = np.repeat(symbol_ids, row)
            span = slice(context * scale, (context + 1) * scale)
            self.slot_symbol[span] = symbols
            self.slot_frequency[span] = row[symbols]
            self.slot_offset[span] = slots - starts[symbols]

    def take(self, table_base):
        """Decode len(table_base) symbols; table_base[i] is the symbol's context index << scale_bits (uint32)."""
        count = len(table_base)
        out = np.empty(count, dtype=np.uint16)
        lanes = len(self.states)
        done = 0
        while done < count:
            first = self.position % lanes
            width = min(lanes - first, count - done)
            state = self.states[first : first + width]
            slot = state & self.mask
            entry = table_base[done : done + width] | slot
            out[done : done + width] = self.slot_symbol[entry]
            state = self.slot_frequency[entry] * (state >> self.scale_bits) + self.slot_offset[entry]
            refill = state < RANS_LOW
            needed = int(np.count_nonzero(refill))
            if needed:
                fresh = self.words[self.word_position : self.word_position + needed]
                state[refill] = (state[refill] << 16) | fresh
                self.word_position += needed
            self.states[first : first + width] = state
            done += width
            self.position += width
        return out

    def finish(self):
        if self.word_position != len(self.words) or not np.all(self.states == RANS_LOW):
            raise ValueError("payload: entropy stream did not end cleanly")


def normalise(counts, scale_bits):
    """Integer frequencies summing to 2**scale_bits, every present symbol keeping a slot: the writer's
    peras.freeform.rans.normalise_frequencies, the same integer arithmetic."""
    counts = np.asarray(counts, dtype=np.int64)
    scale = 1 << scale_bits
    total = int(counts.sum())
    if total == 0:
        frequencies = np.zeros(len(counts), dtype=np.int64)
        frequencies[0] = scale
        return frequencies.astype(np.uint32)
    present = counts > 0
    frequencies = np.where(present, np.maximum(1, (counts * scale + total // 2) // total), 0)
    surplus = int(frequencies.sum()) - scale
    if surplus < 0:
        frequencies[int(np.argmax(counts))] -= surplus
    elif surplus > 0:
        for index in np.argsort(-frequencies, kind="stable"):
            give = min(int(frequencies[index]) - 1, surplus)
            frequencies[index] -= give
            surplus -= give
            if surplus == 0:
                break
    return frequencies.astype(np.uint32)


def parity_tables(full, low, has_escapes, scale_bits):
    """Rows 2t + p: table t restricted to labels (symbol + low) of parity p, the escape symbol kept in both."""
    tables, width = full.shape
    parity = (np.arange(width, dtype=np.int64) + low) & 1
    out = np.zeros((2 * tables, width), dtype=np.uint32)
    for table in range(tables):
        for wanted in (0, 1):
            keep = parity == wanted
            if has_escapes:
                keep[-1] = True
            out[2 * table + wanted] = normalise(np.where(keep, full[table], 0), scale_bits)
    return out


def decode_e8(tensor, small, reader):
    rows, columns = tensor["s"]
    row_scale, column_scale = read_scales(tensor, small, rows, columns)
    row_context = small.take(np.uint8, rows).astype(np.int16)
    column_context = small.take(np.uint8, columns).astype(np.int16) - tensor["t0"]
    contexts, alphabet, low = tensor["K"], tensor["A"], tensor["lo"]
    tables, width = 2 * contexts, max(alphabet, 2)
    full = small.take("<u2", tables * width).reshape(tables, width).astype(np.uint32)
    flag = np.zeros((1, width), dtype=np.uint32)
    flag[0, :2] = small.take("<u2", 2)
    escapes = small.take("<i4", tensor.get("e", 0))
    escape_symbol = alphabet - 1 if len(escapes) else -1
    reader.set_tables(np.concatenate([full, parity_tables(full, low, escape_symbol >= 0, reader.scale_bits), flag]))
    shift = reader.scale_bits
    escape_position = 0

    def labels_of(symbols):
        nonlocal escape_position
        values = symbols.astype(np.int64) + low
        if escape_symbol >= 0:
            escaped = np.flatnonzero(symbols == escape_symbol)
            values[escaped] = escapes[escape_position : escape_position + len(escaped)]
            escape_position += len(escaped)
        return values

    out = np.empty((rows, columns), dtype="<u2")
    block_rows = tensor["b"]  # the writer's blocks of rows, a multiple of eight
    if block_rows <= 0 or block_rows % 8 or rows % 8:
        raise ValueError(f"{tensor['n']}: E8 rows {rows} or blocks of {block_rows} rows are not in eights")
    for start in range(0, rows, block_rows):
        stop = min(rows, start + block_rows)
        stripes = (stop - start) // 8
        flag_base = np.full(stripes * columns, (3 * tables) << shift, dtype=np.uint32)
        halves = reader.take(flag_base).astype(np.int64).reshape(stripes, columns)
        context = row_context[start:stop, None] + column_context[None, :]
        np.clip(context, 0, contexts - 1, out=context)
        key = context.astype(np.int64).reshape(stripes, 8, columns) * 2 + halves[:, None, :]
        first = labels_of(reader.take((key[:, :7].ravel().astype(np.uint32)) << shift)).reshape(stripes, 7, columns)
        need = first.sum(axis=1) & 1
        last = labels_of(reader.take(((tables + key[:, 7] * 2 + need).ravel().astype(np.uint32)) << shift))
        labels = np.concatenate([first, last.reshape(stripes, 1, columns)], axis=1).reshape(stop - start, columns)
        block = labels.astype(np.float32)
        block += 0.5 * np.repeat(halves, 8, axis=0).astype(np.float32)
        block *= row_scale[start:stop, None]
        block *= column_scale[None, :]
        out[start:stop] = bf16_bits(block)
    return out


def shard_name(index, total):
    return f"model-{index + 1:05d}-of-{total:05d}.safetensors"


def read_scales(tensor, small, rows, columns):
    """Row and column scales: through 256-entry palettes, or (st) float16 mantissas times one power of two each."""
    if not tensor.get("st"):
        row_scale = small.take("<f4", 256)[small.take(np.uint8, rows)]
        column_scale = small.take("<f4", 256)[small.take(np.uint8, columns)]
        return row_scale, column_scale
    row_exponent = int(small.take("<i4", 1)[0])
    row_scale = small.take("<f2", rows).astype(np.float32) * np.float32(2.0**row_exponent)
    column_exponent = int(small.take("<i4", 1)[0])
    column_scale = small.take("<f2", columns).astype(np.float32) * np.float32(2.0**column_exponent)
    return row_scale, column_scale


def decode_matrix(tensor, small, reader):
    rows, columns = tensor["s"]
    row_scale, column_scale = read_scales(tensor, small, rows, columns)
    row_context = small.take(np.uint8, rows).astype(np.int16)
    column_context = small.take(np.uint8, columns).astype(np.int16) - tensor["t0"]
    contexts, alphabet = tensor["K"], tensor["A"]
    reader.set_tables(small.take("<u2", contexts * alphabet).reshape(contexts, alphabet))
    escapes = small.take("<i4", tensor.get("e", 0))
    escape_symbol = alphabet - 1 if len(escapes) else -1
    escape_position = 0
    out = np.empty((rows, columns), dtype="<u2")
    block_rows = max(1, BLOCK_ELEMENTS // columns)
    for start in range(0, rows, block_rows):
        stop = min(rows, start + block_rows)
        context = row_context[start:stop, None] + column_context[None, :]
        np.clip(context, 0, contexts - 1, out=context)
        symbols = reader.take(context.astype(np.uint32).ravel() << reader.scale_bits)
        values = symbols.astype(np.int32) + tensor["lo"]
        if escape_symbol >= 0:
            escaped = np.flatnonzero(symbols == escape_symbol)
            values[escaped] = escapes[escape_position : escape_position + len(escaped)]
            escape_position += len(escaped)
        block = values.reshape(stop - start, columns).astype(np.float32)
        block *= row_scale[start:stop, None]
        block *= column_scale[None, :]
        out[start:stop] = bf16_bits(block)
    return out


def decode_chunk(artifact, output, index):
    path = payload_path(artifact)
    header, data_start = read_header(path)
    chunk = header["c"][index]
    tensors = chunk["t"]

    def section(key):
        offset, length = chunk[key]
        with open(path, "rb") as handle:
            handle.seek(data_start + offset)
            return handle.read(length)

    small = Cursor(zstandard.ZstdDecompressor().decompress(section("small"), max_output_size=chunk["sl"]))
    reader = RansReader(
        np.frombuffer(section("states"), dtype="<u4"), np.frombuffer(section("words"), dtype="<u2"), header["S"]
    )
    raw_offset = data_start + chunk["raw"][0]

    entries, offset = {}, 0
    for tensor in tensors:
        size = int(np.prod(tensor["s"], dtype=np.int64)) * 2
        entries[tensor["n"]] = {"dtype": "BF16", "shape": tensor["s"], "data_offsets": [offset, offset + size]}
        offset += size
    encoded = json.dumps(entries, sort_keys=True, separators=(",", ":")).encode()
    encoded += b" " * (-len(encoded) % 8)

    kept = {}
    with open(os.path.join(output, shard_name(index, len(header["c"]))), "wb") as out, open(path, "rb") as payload:
        out.write(struct.pack("<Q", len(encoded)) + encoded)
        for tensor in tensors:
            kind = tensor["k"]
            count = int(np.prod(tensor["s"], dtype=np.int64))
            if kind == "r":
                data = small.take("<u2", count)
            elif kind == "R":
                payload.seek(raw_offset)
                data = np.frombuffer(payload.read(count * 2), dtype="<u2")
                raw_offset += count * 2
            elif kind == "a":
                data = kept[tensor["of"]]
            elif kind == "q":
                data = decode_matrix(tensor, small, reader)
            elif kind == "e":
                data = decode_e8(tensor, small, reader)
            else:
                raise ValueError(f"unknown tensor kind {kind!r}")
            if data.size != count:
                raise ValueError(f"{tensor['n']}: decoded {data.size} values, expected {count}")
            if tensor.get("keep"):
                kept[tensor["n"]] = data
            out.write(memoryview(np.ascontiguousarray(data)).cast("B"))
    reader.finish()


def main(artifact, output, only=None):
    header, _ = read_header(payload_path(artifact))
    total = len(header["c"])
    if only is not None:
        decode_chunk(artifact, output, only)
        return
    if total == 1:
        decode_chunk(artifact, output, 0)
        return
    workers = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    workers = max(1, min(workers, total, 16))
    pending = list(range(total))
    while pending:
        wave, pending = pending[:workers], pending[workers:]
        jobs = [subprocess.Popen([sys.executable, os.path.abspath(__file__), artifact, output, str(i)]) for i in wave]
        codes = [job.wait() for job in jobs]
        if any(codes):
            raise RuntimeError(f"chunk decoders exited with {codes}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else None)
