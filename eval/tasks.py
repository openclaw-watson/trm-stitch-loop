"""Procedural reasoning puzzle generators for CPU TRM/STRM benchmarking.

DO NOT MODIFY THIS FILE DURING STITCH LOOP RUNS.
CI verifies the SHA-256 hash of all files in eval/.

Tasks (all represented as fixed-length 1D integer token grids):
1. sudoku6  : 6x6 Mini-Sudoku (seq_len=36, vocab_size=7, 0=blank, 1..6=digits)
2. maze     : 9x9 Shortest-Path Maze (seq_len=81, vocab_size=5:
              0=wall, 1=open, 2=start, 3=goal, 4=shortest_path)
3. arc_mini : 6x6 Procedural Mini-ARC visual logic rules (seq_len=36, vocab_size=10)
              Task token IDs encode multi-rule spatial reasoning:
              gravity, horizontal reflection, interior flood-fill,
              marker-ray connection, and dominant-color masking.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import random
from typing import Callable


@dataclass(frozen=True)
class TaskSpec:
    name: str
    grid_h: int
    grid_w: int
    vocab_size: int
    num_dev_eval: int
    num_holdout_eval: int
    train_budget_sec: float

    @property
    def seq_len(self) -> int:
        return self.grid_h * self.grid_w


TASK_SPECS: dict[str, TaskSpec] = {
    "sudoku6": TaskSpec(
        name="sudoku6",
        grid_h=6,
        grid_w=6,
        vocab_size=7,
        num_dev_eval=200,
        num_holdout_eval=400,
        train_budget_sec=90.0,
    ),
    "maze": TaskSpec(
        name="maze",
        grid_h=9,
        grid_w=9,
        vocab_size=5,
        num_dev_eval=200,
        num_holdout_eval=400,
        train_budget_sec=90.0,
    ),
    "arc_mini": TaskSpec(
        name="arc_mini",
        grid_h=6,
        grid_w=6,
        vocab_size=10,
        num_dev_eval=200,
        num_holdout_eval=400,
        train_budget_sec=90.0,
    ),
}


# ---------------------------------------------------------------------------
# Task 1: 6x6 Mini-Sudoku (2x3 boxes) with guaranteed unique solution
# ---------------------------------------------------------------------------

def _sudoku6_candidates(board: list[int], idx: int) -> list[int]:
    r, c = divmod(idx, 6)
    br, bc = (r // 2) * 2, (c // 3) * 3
    used = set()
    for k in range(6):
        used.add(board[r * 6 + k])
        used.add(board[k * 6 + c])
    for dr in range(2):
        for dc in range(3):
            used.add(board[(br + dr) * 6 + (bc + dc)])
    return [v for v in range(1, 7) if v not in used]


def _sudoku6_count_solutions(board: list[int], limit: int = 2) -> int:
    # Choose empty cell with minimum remaining values (MRV)
    best_idx = -1
    best_cands: list[int] | None = None
    for i, val in enumerate(board):
        if val == 0:
            cands = _sudoku6_candidates(board, i)
            if not cands:
                return 0
            if best_cands is None or len(cands) < len(best_cands):
                best_idx = i
                best_cands = cands
                if len(cands) == 1:
                    break
    if best_idx == -1:
        return 1
    assert best_cands is not None
    total = 0
    for v in best_cands:
        board[best_idx] = v
        total += _sudoku6_count_solutions(board, limit - total)
        board[best_idx] = 0
        if total >= limit:
            return total
    return total


def _generate_full_sudoku6(rng: random.Random) -> list[int]:
    board = [0] * 36

    def fill(idx: int) -> bool:
        if idx == 36:
            return True
        cands = _sudoku6_candidates(board, idx)
        rng.shuffle(cands)
        for v in cands:
            board[idx] = v
            if fill(idx + 1):
                return True
            board[idx] = 0
        return False

    fill(0)
    return board


def generate_sudoku6_puzzle(
    rng: random.Random,
    min_blanks: int = 16,
    max_blanks: int = 22,
) -> tuple[list[int], list[int]]:
    """Return (puzzle_tokens, solution_tokens) with a guaranteed unique solution."""
    solution = _generate_full_sudoku6(rng)
    puzzle = solution.copy()
    target_blanks = rng.randint(min_blanks, max_blanks)
    order = list(range(36))
    rng.shuffle(order)
    blanks = 0
    for idx in order:
        if blanks >= target_blanks:
            break
        saved = puzzle[idx]
        puzzle[idx] = 0
        if _sudoku6_count_solutions(puzzle.copy(), limit=2) == 1:
            blanks += 1
        else:
            puzzle[idx] = saved
    return puzzle, solution


# ---------------------------------------------------------------------------
# Task 2: 9x9 Shortest-Path Maze (perfect maze + BFS shortest path)
# ---------------------------------------------------------------------------

def generate_maze_puzzle(rng: random.Random) -> tuple[list[int], list[int]]:
    """Generate a 9x9 perfect maze with unique shortest path from start to goal.

    Tokens: 0=wall, 1=open, 2=start, 3=goal, 4=shortest_path_cell
    Target grid keeps walls/open/start/goal and marks intermediate path cells as 4.
    """
    H, W = 9, 9
    grid = [[0] * W for _ in range(H)]

    # Randomized DFS carving on odd coordinates (1, 3, 5, 7)
    start_r, start_c = rng.choice([1, 3, 5, 7]), rng.choice([1, 3, 5, 7])
    grid[start_r][start_c] = 1
    stack = [(start_r, start_c)]
    dirs = [(-2, 0), (2, 0), (0, -2), (0, 2)]

    while stack:
        r, c = stack[-1]
        rng.shuffle(dirs)
        carved = False
        for dr, dc in dirs:
            nr, nc = r + dr, c + dc
            if 1 <= nr < H - 1 and 1 <= nc < W - 1 and grid[nr][nc] == 0:
                grid[r + dr // 2][c + dc // 2] = 1
                grid[nr][nc] = 1
                stack.append((nr, nc))
                carved = True
                break
        if not carved:
            stack.pop()

    # Collect open cells and pick start & goal with non-trivial shortest path (>= 6 steps)
    open_cells = [(r, c) for r in range(H) for c in range(W) if grid[r][c] == 1]

    def bfs_paths(src: tuple[int, int]) -> dict[tuple[int, int], tuple[int, tuple[int, int] | None]]:
        q = deque([src])
        parent: dict[tuple[int, int], tuple[int, tuple[int, int] | None]] = {src: (0, None)}
        while q:
            r, c = q.popleft()
            dist = parent[(r, c)][0]
            for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                nr, nc = r + dr, c + dc
                if 0 <= nr < H and 0 <= nc < W and grid[nr][nc] == 1 and (nr, nc) not in parent:
                    parent[(nr, nc)] = (dist + 1, (r, c))
                    q.append((nr, nc))
        return parent

    src = rng.choice(open_cells)
    tree = bfs_paths(src)
    far_cells = [cell for cell, (d, _) in tree.items() if d >= 6]
    dst = rng.choice(far_cells) if far_cells else max(tree.keys(), key=lambda k: tree[k][0])

    # Reconstruct path
    path: list[tuple[int, int]] = []
    cur: tuple[int, int] | None = dst
    while cur is not None:
        path.append(cur)
        cur = tree[cur][1]

    inp = [row[:] for row in grid]
    inp[src[0]][src[1]] = 2
    inp[dst[0]][dst[1]] = 3

    tgt = [row[:] for row in inp]
    for r, c in path:
        if (r, c) != src and (r, c) != dst:
            tgt[r][c] = 4

    flat_inp = [inp[r][c] for r in range(H) for c in range(W)]
    flat_tgt = [tgt[r][c] for r in range(H) for c in range(W)]
    return flat_inp, flat_tgt


# ---------------------------------------------------------------------------
# Task 3: 6x6 Procedural Mini-ARC (multi-rule visual spatial reasoning)
# ---------------------------------------------------------------------------
# Rule indicator sits at cell (0, 0) in input so a single model learns to switch
# spatial algorithms conditioned on the visual cue token (tokens 5..9), while
# keeping the rest of the 6x6 grid as an abstract 2D scene.

def _arc_gravity_down(rng: random.Random) -> tuple[list[list[int]], list[list[int]]]:
    """Rule 5: All non-zero pixels in rows 1..5 fall down to the bottom of their column."""
    inp = [[0] * 6 for _ in range(6)]
    inp[0][0] = 5
    colors = [1, 2, 3, 4]
    for r in range(1, 6):
        for c in range(6):
            if rng.random() < 0.35:
                inp[r][c] = rng.choice(colors)
    tgt = [[0] * 6 for _ in range(6)]
    tgt[0][0] = 5
    for c in range(6):
        col_vals = [inp[r][c] for r in range(1, 6) if inp[r][c] != 0]
        start_row = 6 - len(col_vals)
        for offset, v in enumerate(col_vals):
            tgt[start_row + offset][c] = v
    return inp, tgt


def _arc_connect_same_color(rng: random.Random) -> tuple[list[list[int]], list[list[int]]]:
    """Rule 6: Pair of same-colored markers on the same row or column get connected."""
    inp = [[0] * 6 for _ in range(6)]
    inp[0][0] = 6
    tgt = [[0] * 6 for _ in range(6)]
    tgt[0][0] = 6

    used_rows: set[int] = set()
    used_cols: set[int] = set()
    for color in rng.sample([1, 2, 3, 4], k=rng.randint(2, 3)):
        if rng.random() < 0.5:
            avail_rows = [r for r in range(1, 6) if r not in used_rows]
            if not avail_rows:
                continue
            r = rng.choice(avail_rows)
            c1, c2 = sorted(rng.sample(range(6), 2))
            if c2 - c1 < 2:
                continue
            used_rows.add(r)
            inp[r][c1] = color
            inp[r][c2] = color
            for c in range(c1, c2 + 1):
                tgt[r][c] = color
        else:
            avail_cols = [c for c in range(1, 6) if c not in used_cols]
            if not avail_cols:
                continue
            c = rng.choice(avail_cols)
            r1, r2 = sorted(rng.sample(range(1, 6), 2))
            if r2 - r1 < 2:
                continue
            used_cols.add(c)
            inp[r1][c] = color
            inp[r2][c] = color
            for r in range(r1, r2 + 1):
                tgt[r][c] = color
    return inp, tgt


def _arc_fill_bounding_box(rng: random.Random) -> tuple[list[list[int]], list[list[int]]]:
    """Rule 7: Hollow rectangle border (rows 1..5, cols 0..5) gets interior filled with color 4."""
    inp = [[0] * 6 for _ in range(6)]
    inp[0][0] = 7
    r1 = rng.randint(1, 2)
    r2 = rng.randint(r1 + 2, 5)
    c1 = rng.randint(0, 2)
    c2 = rng.randint(c1 + 2, 5)
    border_color = rng.choice([1, 2, 3])
    for r in range(r1, r2 + 1):
        for c in range(c1, c2 + 1):
            if r in (r1, r2) or c in (c1, c2):
                inp[r][c] = border_color
    tgt = [row[:] for row in inp]
    for r in range(r1 + 1, r2):
        for c in range(c1 + 1, c2):
            tgt[r][c] = 4
    return inp, tgt


def _arc_mirror_horizontal(rng: random.Random) -> tuple[list[list[int]], list[list[int]]]:
    """Rule 8: Left half (cols 0..2, rows 1..5) is mirrored onto right half (cols 3..5)."""
    inp = [[0] * 6 for _ in range(6)]
    inp[0][0] = 8
    for r in range(1, 6):
        for c in range(3):
            if rng.random() < 0.45:
                inp[r][c] = rng.choice([1, 2, 3, 4])
    tgt = [row[:] for row in inp]
    for r in range(1, 6):
        for c in range(3):
            tgt[r][5 - c] = inp[r][c]
    return inp, tgt


def _arc_keep_majority_color(rng: random.Random) -> tuple[list[list[int]], list[list[int]]]:
    """Rule 9: Keep only the uniquely most frequent non-zero color in rows 1..5."""
    inp = [[0] * 6 for _ in range(6)]
    inp[0][0] = 9
    colors = rng.sample([1, 2, 3, 4], k=3)
    counts = [rng.randint(5, 8), rng.randint(2, 4), rng.randint(1, 2)]
    cells = [(r, c) for r in range(1, 6) for c in range(6)]
    rng.shuffle(cells)
    ptr = 0
    for col, cnt in zip(colors, counts):
        for _ in range(cnt):
            r, c = cells[ptr]
            inp[r][c] = col
            ptr += 1
    majority = colors[0]
    tgt = [[0] * 6 for _ in range(6)]
    tgt[0][0] = 9
    for r in range(1, 6):
        for c in range(6):
            if inp[r][c] == majority:
                tgt[r][c] = majority
    return inp, tgt


_ARC_RULES: list[Callable[[random.Random], tuple[list[list[int]], list[list[int]]]]] = [
    _arc_gravity_down,
    _arc_connect_same_color,
    _arc_fill_bounding_box,
    _arc_mirror_horizontal,
    _arc_keep_majority_color,
]


def generate_arc_mini_puzzle(rng: random.Random) -> tuple[list[int], list[int]]:
    rule_fn = rng.choice(_ARC_RULES)
    inp, tgt = rule_fn(rng)
    return (
        [inp[r][c] for r in range(6) for c in range(6)],
        [tgt[r][c] for r in range(6) for c in range(6)],
    )


def generate_dataset(task_name: str, count: int, seed: int) -> tuple[list[list[int]], list[list[int]]]:
    """Deterministically generate `count` (input, target) pairs for a task."""
    rng = random.Random(seed)
    generators: dict[str, Callable[[random.Random], tuple[list[int], list[int]]]] = {
        "sudoku6": generate_sudoku6_puzzle,
        "maze": generate_maze_puzzle,
        "arc_mini": generate_arc_mini_puzzle,
    }
    if task_name not in generators:
        raise ValueError(f"Unknown task: {task_name}. Choose from {sorted(generators)}")
    gen = generators[task_name]
    inputs: list[list[int]] = []
    targets: list[list[int]] = []
    for _ in range(count):
        x, y = gen(rng)
        inputs.append(x)
        targets.append(y)
    return inputs, targets
