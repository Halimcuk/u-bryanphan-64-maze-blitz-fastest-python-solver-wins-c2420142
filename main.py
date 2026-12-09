#!/usr/bin/env python3
"""Fast exact shortest-path solver for batches of grid mazes.

Reads a batch of mazes and prints the shortest 4-directional path length
from S to E for each maze, or -1 when the exit is unreachable.

Two modes:
  * File mode (the make.fun program/v1 grader): when /input holds one or
    more "<id>.in" files, each case is solved and written to
    "/output/<id>.out".
  * Pipe mode (the public sample check): otherwise the batch is read from
    standard input and the answers are written to standard output.

Input format: first token T (1..64), then per maze "R C" followed by R rows
of C characters ('.' open, '#' wall, 'S' start, 'E' exit).

Speed: one flat bytearray grid, integer cell indices, bytearray visited
flags, list-backed queues, and a bidirectional breadth-first search. Every
meeting of the two frontiers is a candidate path; the search stops once
the next level either side could reach is no shorter than the best
candidate found, which is what makes the answer the true shortest path.
Standard library only, no network, deterministic output.
"""

import os
import sys

WALL = 35   # ord('#')
START = 83  # ord('S')
EXIT = 69   # ord('E')
INF = 1 << 30


def solve_batch(data):
    """Solve every maze in one input blob; return the answer lines."""
    if data[:3] == b'\xef\xbb\xbf':
        data = data[3:]
    tokens = data.split()
    if not tokens:
        return []
    t = int(tokens[0])
    pos = 1
    out = []
    for _ in range(t):
        r = int(tokens[pos])
        c = int(tokens[pos + 1])
        pos += 2
        rows = tokens[pos:pos + r]
        pos += r
        out.append(str(solve_maze(rows, r, c)))
    return out


def expand_level(grid, c, n, q, head, dist_mine, dist_other, seen,
                 my_bit, other_bit):
    """Expand one BFS level; return (new head, best meeting, or None).

    Expands every cell currently in the queue (one level), generating the
    next level. A neighbour already reached from the other side gives a
    candidate path: this level + the other side's distance to it.
    """
    end = len(q)
    d = dist_mine[q[head]] + 1
    best = None
    wall = WALL
    append = q.append  # bound once: one attribute lookup per cell saved
    while head < end:
        u = q[head]
        head += 1
        col = u % c
        if u >= c:
            v = u - c
            if grid[v] != wall:
                s = seen[v]
                if not s:
                    seen[v] = my_bit
                    dist_mine[v] = d
                    append(v)
                elif s == other_bit:
                    cand = d + dist_other[v]
                    if best is None or cand < best:
                        best = cand
        if u + c < n:
            v = u + c
            if grid[v] != wall:
                s = seen[v]
                if not s:
                    seen[v] = my_bit
                    dist_mine[v] = d
                    append(v)
                elif s == other_bit:
                    cand = d + dist_other[v]
                    if best is None or cand < best:
                        best = cand
        if col:
            v = u - 1
            if grid[v] != wall:
                s = seen[v]
                if not s:
                    seen[v] = my_bit
                    dist_mine[v] = d
                    append(v)
                elif s == other_bit:
                    cand = d + dist_other[v]
                    if best is None or cand < best:
                        best = cand
        if col < c - 1:
            v = u + 1
            if grid[v] != wall:
                s = seen[v]
                if not s:
                    seen[v] = my_bit
                    dist_mine[v] = d
                    append(v)
                elif s == other_bit:
                    cand = d + dist_other[v]
                    if best is None or cand < best:
                        best = cand
    return head, best


def solve_maze(rows, r, c):
    """Shortest S->E path length in one maze, or -1."""
    n = r * c
    grid = bytearray().join(rows)
    start = grid.find(START)
    goal = grid.find(EXIT)

    # seen: bit 1 = reached from S, bit 2 = reached from E.
    seen = bytearray(n)
    seen[start] = 1
    seen[goal] = 2
    dist_f = [-1] * n
    dist_b = [-1] * n
    dist_f[start] = 0
    dist_b[goal] = 0
    qf = [start]
    qb = [goal]
    hf = 0
    hb = 0
    # Next level each side would generate (1 past its visited frontier).
    level_f = 1
    level_b = 1
    best = INF

    # Any meeting still undiscovered needs a fresh cell from one side, so
    # it costs at least min(level_f, level_b); stop once that cannot beat
    # the best meeting already found. An exhausted side counts as infinity:
    # it can generate no fresh cell, so only the other side still matters.
    while True:
        eff_f = level_f if hf < len(qf) else INF
        eff_b = level_b if hb < len(qb) else INF
        if min(eff_f, eff_b) >= best:
            break
        if hf < len(qf) and (hb >= len(qb)
                             or len(qf) - hf <= len(qb) - hb):
            hf, found = expand_level(grid, c, n, qf, hf, dist_f, dist_b,
                                     seen, 1, 2)
            level_f += 1
            if found is not None and found < best:
                best = found
        elif hb < len(qb):
            hb, found = expand_level(grid, c, n, qb, hb, dist_b, dist_f,
                                     seen, 2, 1)
            level_b += 1
            if found is not None and found < best:
                best = found
        else:
            break
    return best if best != INF else -1


def main():
    in_dir = '/input'
    try:
        names = sorted(
            name for name in os.listdir(in_dir) if name.endswith('.in')
        )
    except OSError:
        names = []
    if names:
        # Grader mode: one answer file per input case, same stem, .out.
        out_dir = '/output'
        os.makedirs(out_dir, exist_ok=True)
        for name in names:
            with open(os.path.join(in_dir, name), 'rb') as fh:
                data = fh.read()
            answers = solve_batch(data)
            out_path = os.path.join(out_dir, name[:-3] + '.out')
            with open(out_path, 'wb') as fh:
                fh.write(('\n'.join(answers) + '\n').encode())
    else:
        data = sys.stdin.buffer.read()
        answers = solve_batch(data)
        sys.stdout.write('\n'.join(answers) + ('\n' if answers else ''))


if __name__ == '__main__':
    main()
