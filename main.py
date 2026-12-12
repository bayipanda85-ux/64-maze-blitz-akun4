"""Fast exact shortest-path solver for batches of grid mazes.

Each maze becomes one big integer bitmask: one bit per cell, plus
a padding wall bit at the end of every row so left/right shifts
can never wrap into the next row. A whole BFS frontier then
expands in four big-int shifts and a mask, instead of visiting
cells one by one in Python. The search runs from both ends at
once and always grows the smaller frontier; the first time the
two visited sets touch, the level counts add up to the exact
shortest distance, because any shorter path would already have
made the visited sets overlap a level earlier.
"""

import os
import sys

# '#' becomes '0' (wall); '.', 'S' and 'E' become '1' (open).
_TO_BITS = bytes.maketrans(b"#SE.", b"0111")


def solve_one(rows, width):
    """Shortest S->E step count for one maze, or -1 if unreachable."""
    stride = width + 1  # one padding wall bit per row
    bits = bytearray()
    start_index = -1
    exit_index = -1
    for r, row in enumerate(rows):
        s = row.find(b"S")
        if s >= 0:
            start_index = r * stride + s
        e = row.find(b"E")
        if e >= 0:
            exit_index = r * stride + e
        bits += row.translate(_TO_BITS)
        bits += b"0"
    total = len(bits)
    open_mask = int(bits, 2)
    # String index i is bit (total - 1 - i) of the integer.
    start = 1 << (total - 1 - start_index)
    target = 1 << (total - 1 - exit_index)

    frontier_f = start
    frontier_b = target
    visited_f = start
    visited_b = target
    dist_f = 0
    dist_b = 0
    size_f = 1
    size_b = 1

    while frontier_f and frontier_b:
        # Grow whichever frontier is smaller; either direction is
        # exact because the overlap test runs after every level.
        # Sizes are cached so each level pays one bit_count, on the
        # frontier it just built, instead of recounting both.
        if size_f <= size_b:
            f = frontier_f
            frontier_f = (
                ((f << 1) | (f >> 1) | (f << stride) | (f >> stride))
                & open_mask
                & ~visited_f
            )
            dist_f += 1
            if frontier_f & visited_b:
                return dist_f + dist_b
            visited_f |= frontier_f
            size_f = frontier_f.bit_count()
        else:
            f = frontier_b
            frontier_b = (
                ((f << 1) | (f >> 1) | (f << stride) | (f >> stride))
                & open_mask
                & ~visited_b
            )
            dist_b += 1
            if frontier_b & visited_f:
                return dist_f + dist_b
            visited_b |= frontier_b
            size_b = frontier_b.bit_count()
    return -1


def solve_batch(data: bytes):
    """Parse one batch (T, then R C and R rows per maze) and solve."""
    tokens = data.split()
    if not tokens:
        return []
    count = int(tokens[0])
    pos = 1
    answers = []
    for _ in range(count):
        rows_n = int(tokens[pos])
        cols_n = int(tokens[pos + 1])
        pos += 2
        rows = tokens[pos:pos + rows_n]
        pos += rows_n
        answers.append(str(solve_one(rows, cols_n)))
    return answers


def main() -> None:
    in_dir = "/input"
    names = []
    if os.path.isdir(in_dir):
        names = [n for n in sorted(os.listdir(in_dir)) if n.endswith(".in")]
    if names:
        os.makedirs("/output", exist_ok=True)
        for name in names:
            with open(os.path.join(in_dir, name), "rb") as fh:
                answers = solve_batch(fh.read())
            out_path = os.path.join("/output", name[:-3] + ".out")
            with open(out_path, "w", encoding="utf-8") as fh:
                fh.write("\n".join(answers) + "\n")
            os.chmod(out_path, 0o644)
    else:
        # Local sample check: stdin in, stdout out.
        answers = solve_batch(sys.stdin.buffer.read())
        sys.stdout.write("\n".join(answers) + "\n")


if __name__ == "__main__":
    main()
