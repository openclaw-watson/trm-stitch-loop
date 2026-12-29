"""Benchmark v2: Paper-grade procedural reasoning suite for CPU TRM/STRM.

DO NOT MODIFY THIS FILE DURING STITCH LOOP RUNS.
CI verifies eval/ immutability and enforces strict domain-agnosticism in src/.

Tasks (all represented as 1D flattened 2D integer grids):
1. sudoku9  : Real 9x9 Sudoku (3x3 boxes, 38-46 blanks, unique solution; vocab 0..9)
2. maze15   : 15x15 Shortest-Path Maze (path len >= 16; vocab 0..4)
3. maze_ood : Zero-Shot OOD Size Extrapolation — trained ONLY on 9x9 mazes,
              evaluated zero-shot on unseen 15x15 mazes! (vocab 0..4)
4. arc_comp : 8x8 Compositional 2-step visual-spatial reasoning across 6 rules
              (vocab 0..11; rule token at (0, 0) in 6..11)
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import random
from typing import Callable


@dataclass(frozen=True)
class TaskSpec:
    name: str
    train_h: int
    train_w: int
    eval_h: int
    eval_w: int
    vocab_size: int
    num_train: int
    num_dev_eval: int
    num_holdout_eval: int
    max_train_samples: int
    train_budget_sec: float

    @property
    def train_seq_len(self) -> int:
        return self.train_h * self.train_w

    @property
    def eval_seq_len(self) -> int:
        return self.eval_h * self.eval_w


TASK_SPECS: dict[str, TaskSpec] = {
    "sudoku9": TaskSpec(
        name="sudoku9",
        train_h=9,
        train_w=9,
        eval_h=9,
        eval_w=9,
        vocab_size=10,
        num_train=2000,
        num_dev_eval=200,
        num_holdout_eval=400,
        max_train_samples=32000,
        train_budget_sec=210.0,
    ),
    "maze15": TaskSpec(
        name="maze15",
        train_h=15,
        train_w=15,
        eval_h=15,
        eval_w=15,
        vocab_size=5,
        num_train=2000,
        num_dev_eval=200,
        num_holdout_eval=400,
        max_train_samples=16000,
        train_budget_sec=210.0,
    ),
    "maze_ood": TaskSpec(
        name="maze_ood",
        train_h=9,
        train_w=9,
        eval_h=15,
        eval_w=15,
        vocab_size=5,
        num_train=2000,
        num_dev_eval=200,
        num_holdout_eval=400,
        max_train_samples=32000,
        train_budget_sec=210.0,
    ),
    "arc_comp": TaskSpec(
        name="arc_comp",
        train_h=8,
        train_w=8,
        eval_h=8,
        eval_w=8,
        vocab_size=12,
        num_train=2000,
        num_dev_eval=200,
        num_holdout_eval=400,
        max_train_samples=32000,
        train_budget_sec=210.0,
    ),
}


# ---------------------------------------------------------------------------
# Task 1: Real 9x9 Sudoku (bitmask MRV solver, unique solution guaranteed)
# ---------------------------------------------------------------------------

_BOX_IDX_9 = [(r // 3) * 3 + (c // 3) for r in range(9) for c in range(9)]
_FULL_MASK_9 = 0x1FF


def _sudoku9_count_solutions(board: list[int], limit: int = 2) -> int:
    row_m = [0] * 9
    col_m = [0] * 9
    box_m = [0] * 9
    empties: list[int] = []
    for i, v in enumerate(board):
        if v:
            bit = 1 << (v - 1)
            r, c = divmod(i, 9)
            b = _BOX_IDX_9[i]
            if (row_m[r] | col_m[c] | box_m[b]) & bit:
                return 0
            row_m[r] |= bit
            col_m[c] |= bit
            box_m[b] |= bit
        else:
            empties.append(i)

    def dfs(rem: list[int]) -> int:
        if not rem:
            return 1
        best_pos = -1
        best_avail = 0
        best_cnt = 10
        for idx_in_rem, cell in enumerate(rem):
            r, c = divmod(cell, 9)
            avail = _FULL_MASK_9 & ~(row_m[r] | col_m[c] | box_m[_BOX_IDX_9[cell]])
            cnt = avail.bit_count()
            if cnt == 0:
                return 0
            if cnt < best_cnt:
                best_cnt = cnt
                best_pos = idx_in_rem
                best_avail = avail
                if cnt == 1:
                    break
        cell = rem.pop(best_pos)
        r, c = divmod(cell, 9)
        b = _BOX_IDX_9[cell]
        total = 0
        avail = best_avail
        while avail:
            bit = avail & -avail
            avail ^= bit
            row_m[r] |= bit
            col_m[c] |= bit
            box_m[b] |= bit
            total += dfs(rem)
            row_m[r] ^= bit
            col_m[c] ^= bit
            box_m[b] ^= bit
            if total >= limit:
                rem.insert(best_pos, cell)
                return total
        rem.insert(best_pos, cell)
        return total

    return dfs(empties)


def _generate_full_sudoku9(rng: random.Random) -> list[int]:
    """Generate a diverse valid 9x9 solved Sudoku grid via diagonal-box seeding + MRV DFS."""
    board = [0] * 81
    row_m = [0] * 9
    col_m = [0] * 9
    box_m = [0] * 9

    # Fill the 3 independent diagonal 3x3 boxes uniformly at random
    for box_k in range(3):
        digits = list(range(1, 10))
        rng.shuffle(digits)
        ptr = 0
        for dr in range(3):
            for dc in range(3):
                r = box_k * 3 + dr
                c = box_k * 3 + dc
                val = digits[ptr]
                ptr += 1
                idx = r * 9 + c
                board[idx] = val
                bit = 1 << (val - 1)
                row_m[r] |= bit
                col_m[c] |= bit
                box_m[_BOX_IDX_9[idx]] |= bit

    empties = [i for i, v in enumerate(board) if v == 0]

    def fill(rem: list[int]) -> bool:
        if not rem:
            return True
        best_pos = -1
        best_avail = 0
        best_cnt = 10
        for idx_in_rem, cell in enumerate(rem):
            r, c = divmod(cell, 9)
            avail = _FULL_MASK_9 & ~(row_m[r] | col_m[c] | box_m[_BOX_IDX_9[cell]])
            cnt = avail.bit_count()
            if cnt == 0:
                return False
            if cnt < best_cnt:
                best_cnt = cnt
                best_pos = idx_in_rem
                best_avail = avail
                if cnt == 1:
                    break
        cell = rem.pop(best_pos)
        r, c = divmod(cell, 9)
        b = _BOX_IDX_9[cell]
        cands = []
        avail = best_avail
        while avail:
            bit = avail & -avail
            avail ^= bit
            cands.append(bit)
        rng.shuffle(cands)
        for bit in cands:
            board[cell] = bit.bit_length()
            row_m[r] |= bit
            col_m[c] |= bit
            box_m[b] |= bit
            if fill(rem):
                return True
            board[cell] = 0
            row_m[r] ^= bit
            col_m[c] ^= bit
            box_m[b] ^= bit
        rem.insert(best_pos, cell)
        return False

    fill(empties)
    return board


def generate_sudoku9_puzzle(
    rng: random.Random,
    min_blanks: int = 38,
    max_blanks: int = 46,
) -> tuple[list[int], list[int]]:
    """Return (puzzle_tokens, solution_tokens) for 9x9 Sudoku with unique solution."""
    solution = _generate_full_sudoku9(rng)
    puzzle = solution.copy()
    target_blanks = rng.randint(min_blanks, max_blanks)
    order = list(range(81))
    rng.shuffle(order)
    blanks = 0
    for idx in order:
        if blanks >= target_blanks:
            break
        saved = puzzle[idx]
        puzzle[idx] = 0
        if _sudoku9_count_solutions(puzzle, limit=2) == 1:
            blanks += 1
        else:
            puzzle[idx] = saved
    return puzzle, solution


# ---------------------------------------------------------------------------
# Tasks 2 & 3: Parametric HxW Perfect Shortest-Path Maze (9x9 and 15x15)
# ---------------------------------------------------------------------------

def generate_maze_puzzle(
    rng: random.Random,
    height: int = 15,
    width: int = 15,
    min_path_len: int | None = None,
) -> tuple[list[int], list[int]]:
    """Generate an odd-dimension HxW perfect maze with unique shortest path.

    Tokens: 0=wall, 1=open, 2=start, 3=goal, 4=shortest_path_cell
    """
    H, W = height, width
    if min_path_len is None:
        min_path_len = max(6, (H + W) // 2 + 1)

    grid = [[0] * W for _ in range(H)]
    odd_rows = list(range(1, H - 1, 2))
    odd_cols = list(range(1, W - 1, 2))
    start_r, start_c = rng.choice(odd_rows), rng.choice(odd_cols)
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
    far_cells = [cell for cell, (d, _) in tree.items() if d >= min_path_len]
    dst = rng.choice(far_cells) if far_cells else max(tree.keys(), key=lambda k: tree[k][0])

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
# Task 4: 8x8 Compositional Multi-Step Mini-ARC (6 2-step visual rules)
# ---------------------------------------------------------------------------
# Rule token sits at (0, 0) in {6, 7, 8, 9, 10, 11}; colors live in {1..5}.

def _arc8_gravity_and_mirror(rng: random.Random) -> tuple[list[list[int]], list[list[int]]]:
    """Rule 6: Pixels in left half (rows 1..7, cols 0..3) drop via gravity, then mirror horizontally."""
    inp = [[0] * 8 for _ in range(8)]
    inp[0][0] = 6
    for r in range(1, 8):
        for c in range(4):
            if rng.random() < 0.35:
                inp[r][c] = rng.randint(1, 4)
    tgt = [[0] * 8 for _ in range(8)]
    tgt[0][0] = 6
    for c in range(4):
        vals = [inp[r][c] for r in range(1, 8) if inp[r][c] != 0]
        start_r = 8 - len(vals)
        for off, v in enumerate(vals):
            tgt[start_r + off][c] = v
            tgt[start_r + off][7 - c] = v
    return inp, tgt


def _arc8_box_fill_and_shift_right(rng: random.Random) -> tuple[list[list[int]], list[list[int]]]:
    """Rule 7: Hollow rectangle in cols 0..5 gets interior filled with color 5 AND shifted right by 1 col."""
    inp = [[0] * 8 for _ in range(8)]
    inp[0][0] = 7
    r1 = rng.randint(1, 3)
    r2 = rng.randint(r1 + 2, 7)
    c1 = rng.randint(0, 2)
    c2 = rng.randint(c1 + 2, 6)
    border = rng.randint(1, 4)
    for r in range(r1, r2 + 1):
        for c in range(c1, c2 + 1):
            if r in (r1, r2) or c in (c1, c2):
                inp[r][c] = border
    tgt = [[0] * 8 for _ in range(8)]
    tgt[0][0] = 7
    for r in range(r1, r2 + 1):
        for c in range(c1, c2 + 1):
            val = border if (r in (r1, r2) or c in (c1, c2)) else 5
            tgt[r][c + 1] = val
    return inp, tgt


def _arc8_connect_and_halo(rng: random.Random) -> tuple[list[list[int]], list[list[int]]]:
    """Rule 8: Connect two same-color markers on same row/col, then paint 4-neighbors of the segment with color 5."""
    inp = [[0] * 8 for _ in range(8)]
    inp[0][0] = 8
    tgt = [[0] * 8 for _ in range(8)]
    tgt[0][0] = 8
    color = rng.randint(1, 4)
    seg: list[tuple[int, int]] = []
    if rng.random() < 0.5:
        r = rng.randint(2, 6)
        c1 = rng.randint(1, 3)
        c2 = rng.randint(c1 + 2, 6)
        inp[r][c1] = color
        inp[r][c2] = color
        seg = [(r, c) for c in range(c1, c2 + 1)]
    else:
        c = rng.randint(1, 6)
        r1 = rng.randint(2, 4)
        r2 = rng.randint(r1 + 2, 6)
        inp[r1][c] = color
        inp[r2][c] = color
        seg = [(r, c) for r in range(r1, r2 + 1)]
    seg_set = set(seg)
    for r, c in seg:
        tgt[r][c] = color
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nr, nc = r + dr, c + dc
            if 1 <= nr < 8 and 0 <= nc < 8 and (nr, nc) not in seg_set:
                tgt[nr][nc] = 5
    return inp, tgt


def _arc8_ray_until_wall(rng: random.Random) -> tuple[list[list[int]], list[list[int]]]:
    """Rule 9: Each colored emitter (1..4) casts a rightward ray until hitting wall color 5 or edge."""
    inp = [[0] * 8 for _ in range(8)]
    inp[0][0] = 9
    # Place walls (color 5)
    for r in range(1, 8):
        for c in range(2, 8):
            if rng.random() < 0.22:
                inp[r][c] = 5
    # Place 2-4 emitters on distinct rows
    for r in rng.sample(range(1, 8), k=rng.randint(2, 4)):
        c = rng.randint(0, 3)
        inp[r][c] = rng.randint(1, 4)
    tgt = [row[:] for row in inp]
    for r in range(1, 8):
        for c in range(8):
            if 1 <= inp[r][c] <= 4:
                col = inp[r][c]
                for nc in range(c + 1, 8):
                    if inp[r][nc] == 5:
                        break
                    tgt[r][nc] = col
    return inp, tgt


def _arc8_majority_keep_and_gravity(rng: random.Random) -> tuple[list[list[int]], list[list[int]]]:
    """Rule 10: Filter to the uniquely most frequent color (1..4) in rows 1..7, then apply downward gravity."""
    inp = [[0] * 8 for _ in range(8)]
    inp[0][0] = 10
    colors = rng.sample([1, 2, 3, 4], k=3)
    counts = [rng.randint(7, 11), rng.randint(3, 5), rng.randint(1, 2)]
    cells = [(r, c) for r in range(1, 8) for c in range(8)]
    rng.shuffle(cells)
    ptr = 0
    for col, cnt in zip(colors, counts):
        for _ in range(cnt):
            r, c = cells[ptr]
            inp[r][c] = col
            ptr += 1
    maj = colors[0]
    tgt = [[0] * 8 for _ in range(8)]
    tgt[0][0] = 10
    for c in range(8):
        cnt_col = sum(1 for r in range(1, 8) if inp[r][c] == maj)
        for off in range(cnt_col):
            tgt[7 - off][c] = maj
    return inp, tgt


def _arc8_enclosed_flood(rng: random.Random) -> tuple[list[list[int]], list[list[int]]]:
    """Rule 11: Flood-fill all empty cells enclosed inside a closed color-1 loop (rows 1..7) with color 5."""
    inp = [[0] * 8 for _ in range(8)]
    inp[0][0] = 11
    # Build a 1-box or L-shaped closed loop border in rows 1..7, cols 0..7
    r1 = rng.randint(1, 3)
    r2 = rng.randint(r1 + 2, 7)
    c1 = rng.randint(0, 3)
    c2 = rng.randint(c1 + 2, 7)
    border = rng.randint(1, 4)
    for r in range(r1, r2 + 1):
        for c in range(c1, c2 + 1):
            if r in (r1, r2) or c in (c1, c2):
                inp[r][c] = border
    # Optionally add stray noise outside the box
    for _ in range(rng.randint(1, 4)):
        rr, cc = rng.randint(1, 7), rng.randint(0, 7)
        if not (r1 <= rr <= r2 and c1 <= cc <= c2):
            inp[rr][cc] = rng.randint(1, 4)

    # True BFS exterior flood from boundary of rows 1..7
    visited = [[False] * 8 for _ in range(8)]
    q: deque[tuple[int, int]] = deque()
    for r in range(1, 8):
        for c in range(8):
            if (r in (1, 7) or c in (0, 7)) and inp[r][c] == 0:
                visited[r][c] = True
                q.append((r, c))
    while q:
        r, c = q.popleft()
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nr, nc = r + dr, c + dc
            if 1 <= nr < 8 and 0 <= nc < 8 and not visited[nr][nc] and inp[nr][nc] == 0:
                visited[nr][nc] = True
                q.append((nr, nc))

    tgt = [row[:] for row in inp]
    for r in range(1, 8):
        for c in range(8):
            if inp[r][c] == 0 and not visited[r][c]:
                tgt[r][c] = 5
    return inp, tgt


_ARC_COMP_RULES: list[Callable[[random.Random], tuple[list[list[int]], list[list[int]]]]] = [
    _arc8_gravity_and_mirror,
    _arc8_box_fill_and_shift_right,
    _arc8_connect_and_halo,
    _arc8_ray_until_wall,
    _arc8_majority_keep_and_gravity,
    _arc8_enclosed_flood,
]


def generate_arc_comp_puzzle(rng: random.Random) -> tuple[list[int], list[int]]:
    rule_fn = rng.choice(_ARC_COMP_RULES)
    inp, tgt = rule_fn(rng)
    return (
        [inp[r][c] for r in range(8) for c in range(8)],
        [tgt[r][c] for r in range(8) for c in range(8)],
    )


def generate_dataset(
    task_name: str,
    count: int,
    seed: int,
    mode: str = "eval",
) -> tuple[list[list[int]], list[list[int]]]:
    """Deterministically generate `count` (input, target) pairs for a v2 task.

    `mode` is `"train"` or `"eval"` — for `maze_ood`, `"train"` generates 9x9 mazes
    while `"eval"` generates 15x15 mazes to test zero-shot OOD size extrapolation!
    """
    if task_name not in TASK_SPECS:
        raise ValueError(f"Unknown task: {task_name}. Choose from {sorted(TASK_SPECS)}")
    rng = random.Random(seed)
    inputs: list[list[int]] = []
    targets: list[list[int]] = []

    for _ in range(count):
        if task_name == "sudoku9":
            x, y = generate_sudoku9_puzzle(rng)
        elif task_name == "maze15":
            x, y = generate_maze_puzzle(rng, height=15, width=15, min_path_len=16)
        elif task_name == "maze_ood":
            if mode == "train":
                x, y = generate_maze_puzzle(rng, height=9, width=9, min_path_len=6)
            else:
                x, y = generate_maze_puzzle(rng, height=15, width=15, min_path_len=16)
        elif task_name == "arc_comp":
            x, y = generate_arc_comp_puzzle(rng)
        else:
            raise ValueError(f"Unhandled task: {task_name}")
        inputs.append(x)
        targets.append(y)
    return inputs, targets
