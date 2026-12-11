"""Interleaved rANS encoder. The matching decoder is decoder/decode.py (RansReader).

State convention (32-bit states, 16-bit words, lower bound 2**16): before coding a symbol with frequency f the
encoder emits one word when state >= f << (32 - scale_bits). The decoder walks the symbols forwards and lane j
codes the symbols whose stream position is j modulo the lane count; words are read lane by lane inside each run of
consecutive positions. The encoder therefore walks the same runs backwards and lays its words out forwards.
"""

import numpy as np

RANS_LOW = 1 << 16
SCALE_BITS = 14


def normalise_frequencies(counts: np.ndarray, scale_bits: int = SCALE_BITS) -> np.ndarray:
    """Integer frequencies summing to 2**scale_bits; every symbol that occurs keeps at least one slot."""
    counts = np.asarray(counts, dtype=np.int64)
    scale = 1 << scale_bits
    total = int(counts.sum())
    if total == 0:
        frequencies = np.zeros(len(counts), dtype=np.int64)
        frequencies[0] = scale
        return frequencies.astype(np.uint32)
    present = counts > 0
    if int(present.sum()) > scale:
        raise ValueError("more distinct symbols than rANS slots")
    frequencies = np.where(present, np.maximum(1, (counts * scale + total // 2) // total), 0)
    surplus = int(frequencies.sum()) - scale
    if surplus < 0:
        frequencies[int(np.argmax(counts))] -= surplus
    elif surplus > 0:
        # Take the excess from the largest entries, never below one slot.
        for index in np.argsort(-frequencies, kind="stable"):
            give = min(int(frequencies[index]) - 1, surplus)
            frequencies[index] -= give
            surplus -= give
            if surplus == 0:
                break
    assert int(frequencies.sum()) == scale and bool(np.all(frequencies[present] >= 1))
    return frequencies.astype(np.uint32)


def entropy_bits(counts: np.ndarray, frequencies: np.ndarray, scale_bits: int = SCALE_BITS) -> float:
    """Bits the coder spends on `counts` occurrences under the normalised `frequencies`."""
    used = counts > 0
    return float(np.sum(counts[used] * (scale_bits - np.log2(frequencies[used].astype(np.float64)))))


def position_runs(start: int, count: int, lanes: int) -> list[tuple[int, int, int]]:
    """Split stream positions [start, start + count) into runs that stay inside one pass over the lanes.

    Returns (offset inside the block, first lane, width) in stream order, exactly as the decoder walks them."""
    runs, offset = [], 0
    while offset < count:
        first = (start + offset) % lanes
        width = min(lanes - first, count - offset)
        runs.append((offset, first, width))
        offset += width
    return runs


class RansWriter:
    """Encodes blocks of symbols back to front. Feed the blocks in REVERSE stream order."""

    def __init__(self, total_symbols: int, lanes: int, scale_bits: int = SCALE_BITS):
        self.lanes = lanes
        self.scale_bits = scale_bits
        self.states = np.full(lanes, RANS_LOW, dtype=np.uint64)
        self.end = total_symbols
        self.words: list[np.ndarray] = []

    def push_block(self, entries: np.ndarray, frequencies: np.ndarray, starts: np.ndarray) -> None:
        """Code one block that ends where the previously pushed block began.

        entries[i] indexes the flattened [context, symbol] tables `frequencies` and `starts` (cumulative starts)."""
        count = len(entries)
        begin = self.end - count
        shift = np.uint64(32 - self.scale_bits)
        scale_bits = np.uint64(self.scale_bits)
        frequencies = frequencies.astype(np.uint64)
        starts = starts.astype(np.uint64)
        for offset, first, width in reversed(position_runs(begin, count, self.lanes)):
            entry = entries[offset : offset + width]
            frequency = frequencies[entry]
            state = self.states[first : first + width].copy()
            emit = state >= (frequency << shift)
            if emit.any():
                self.words.append((state[emit] & np.uint64(0xFFFF)).astype("<u2"))
                state[emit] >>= np.uint64(16)
            state = ((state // frequency) << scale_bits) + (state % frequency) + starts[entry]
            self.states[first : first + width] = state
        self.end = begin

    def finish(self) -> tuple[np.ndarray, np.ndarray]:
        """(decoder start states as uint32, word stream as uint16) once every block has been pushed."""
        if self.end != 0:
            raise ValueError(f"{self.end} symbols were never pushed")
        words = np.concatenate(self.words[::-1]) if self.words else np.zeros(0, dtype="<u2")
        return self.states.astype("<u4"), words


def pick_lanes(total_symbols: int, max_lanes: int) -> int:
    """Largest power of two up to max_lanes that still leaves at least 64 passes over the lanes."""
    lanes = 1
    while lanes * 2 <= max_lanes and lanes * 2 * 64 <= total_symbols:
        lanes *= 2
    return lanes
