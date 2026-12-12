#!/usr/bin/env python3
"""Exact shortest paths for batches of grid mazes, fast in pure Python.

Idea: pack a whole maze into one big integer. Every cell owns one
bit, and each row gets one extra padding bit that is always a wall,
so shifting the integer left or right by one moves a frontier
sideways without ever wrapping around a row edge; shifting by the
row stride moves it up or down. One BFS level is therefore four
shifts, two masks, and no per-cell Python work at all -- CPython's
big-int code does the walking in C.

The search is bidirectional: one frontier grows from S, the other
from E, and each step expands whichever frontier currently holds
fewer cells. That choice is safe for exactness. Before a step, the
two visited regions are disjoint balls of radius df and db, so no
S-E path of length df + db or less can exist (its middle cell would
sit in both balls). The first step that makes the regions touch
therefore completes a path of exactly df + db + 1 steps, and
nothing shorter was possible.

Input format per file: T, then for each maze "R C" followed by R
rows over ".#SE". Output: one integer per maze, the 4-directional
shortest distance from S to E, or -1 when E is unreachable.
"""

import os
import sys

# Translate a grid row straight into bit characters: walls become
# '0', every walkable cell (floor, start, exit) becomes '1'.
ROW_TO_BITS = bytes.maketrans(b"#SE.", b"0111")


def pack(rows, cols):
    """Return (open_mask, start_bit, exit_bit, stride) for a maze."""
    stride = cols + 1  # the +1 is the padding wall at each row end
    chunks = []
    start_at = exit_at = -1
    for r, row in enumerate(rows):
        s = row.find(b"S")
        if s >= 0:
            start_at = r * stride + s
        e = row.find(b"E")
        if e >= 0:
            exit_at = r * stride + e
        chunks.append(row.translate(ROW_TO_BITS))
        chunks.append(b"0")  # padding wall
    bits = b"".join(chunks)
    total = len(bits)
    # int(bits, 2) puts the first cell in the most significant bit,
    # so cell index i lives at bit position total - 1 - i.
    open_mask = int(bits, 2)
    # A missing S or E yields bit 0, which shortest() reports as -1
    # instead of inventing a cell outside the grid.
    start_bit = 1 << (total - 1 - start_at) if start_at >= 0 else 0
    exit_bit = 1 << (total - 1 - exit_at) if exit_at >= 0 else 0
    return open_mask, start_bit, exit_bit, stride


def shortest(rows, cols):
    """Bidirectional bitset BFS; exact distance or -1."""
    open_mask, start, target, stride = pack(rows, cols)
    if not start or not target:
        return -1  # a maze missing S or E has no path to find
    if start == target:
        return 0
    # Each side: [frontier, visited, distance, frontier size]. The
    # size is cached from when the frontier was built, so choosing
    # the smaller side costs no fresh bit_count over a huge integer
    # on every level -- only the side that just grew is recounted.
    sides = [[start, start, 0, 1], [target, target, 0, 1]]
    while sides[0][0] and sides[1][0]:
        i = 0 if sides[0][3] <= sides[1][3] else 1
        me, other = sides[i], sides[1 - i]
        f = me[0]
        me[0] = (
            ((f << 1) | (f >> 1) | (f << stride) | (f >> stride))
            & open_mask
            & ~me[1]
        )
        me[2] += 1
        if me[0] & other[1]:
            return sides[0][2] + sides[1][2]
        me[1] |= me[0]
        me[3] = me[0].bit_count()
    return -1


def solve(data: bytes):
    """Parse one batch from raw bytes and return answer strings.

    Splitting on whitespace gives every token at once -- counts and
    grid rows alike -- which is the fastest honest parse available
    in the standard library.
    """
    tokens = data.split()
    if not tokens:
        return []
    pos = 1
    answers = []
    for _ in range(int(tokens[0])):
        rows_n, cols_n = int(tokens[pos]), int(tokens[pos + 1])
        pos += 2
        answers.append(str(shortest(tokens[pos:pos + rows_n], cols_n)))
        pos += rows_n
    return answers


def main() -> None:
    names = []
    if os.path.isdir("/input"):
        names = sorted(n for n in os.listdir("/input") if n.endswith(".in"))
    if not names:
        # No mounted tests: behave like a filter for sample checks.
        answers = solve(sys.stdin.buffer.read())
        sys.stdout.write("\n".join(answers) + ("\n" if answers else ""))
        return
    os.makedirs("/output", exist_ok=True)
    for name in names:
        with open(os.path.join("/input", name), "rb") as handle:
            answers = solve(handle.read())
        out_path = os.path.join("/output", name[:-3] + ".out")
        with open(out_path, "w", encoding="utf-8") as handle:
            handle.write("\n".join(answers) + "\n")
        os.chmod(out_path, 0o644)


if __name__ == "__main__":
    main()
