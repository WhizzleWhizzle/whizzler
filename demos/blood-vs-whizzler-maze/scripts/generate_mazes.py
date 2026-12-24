#!/usr/bin/env python3
"""Generate deterministic 21x21, 31x31, and 51x51 mazes for the Blood vs Whizzler 3D race.

Each maze is a W x H grid of navigable cells with crisp thin walls between non-adjacent cells.
We carve a long-corridor spanning tree via iterative randomized DFS, add subtle braiding (6%)
so the BFS wavefront visibly splits around loops to find the true shortest path, and choose
a start/goal pair with high exploration coverage for maximum visual drama.
"""

from __future__ import annotations

import json
import random
from collections import deque
from pathlib import Path

PRESETS = [
    {"id": "21x21", "label": "21×21 Compact", "width": 21, "height": 21, "seed": 202621, "repeats": 25000, "braid": 0.06},
    {"id": "31x31", "label": "31×31 Standard", "width": 31, "height": 31, "seed": 202631, "repeats": 12000, "braid": 0.06},
    {"id": "51x51", "label": "51×51 Mega", "width": 51, "height": 51, "seed": 202651, "repeats": 4000, "braid": 0.05},
]

# Directions: N, E, S, W
DIRS = [(-1, 0), (0, 1), (1, 0), (0, -1)]


def generate_maze(width: int, height: int, seed: int, braid: float) -> dict:
    rng = random.Random(seed)
    n = width * height
    adj: list[list[int]] = [[] for _ in range(n)]
    visited = [False] * n

    def idx(r: int, c: int) -> int:
        return r * width + c

    # Iterative randomized DFS (recursive backtracker) from (0, 0)
    start_cell = 0
    visited[start_cell] = True
    stack = [start_cell]

    while stack:
        u = stack[-1]
        ur, uc = divmod(u, width)
        neighbors = []
        for dr, dc in DIRS:
            nr, nc = ur + dr, uc + dc
            if 0 <= nr < height and 0 <= nc < width:
                v = idx(nr, nc)
                if not visited[v]:
                    neighbors.append(v)
        if neighbors:
            v = rng.choice(neighbors)
            visited[v] = True
            adj[u].append(v)
            adj[v].append(u)
            stack.append(v)
        else:
            stack.pop()

    # Controlled braiding: open a small fraction of dead-ends to create interesting BFS splits
    dead_ends = [u for u in range(n) if len(adj[u]) == 1]
    rng.shuffle(dead_ends)
    braid_target = int(len(dead_ends) * braid)
    opened = 0
    for u in dead_ends:
        if opened >= braid_target:
            break
        if len(adj[u]) != 1:
            continue
        ur, uc = divmod(u, width)
        candidates = []
        for dr, dc in DIRS:
            nr, nc = ur + dr, uc + dc
            if 0 <= nr < height and 0 <= nc < width:
                v = idx(nr, nc)
                if v not in adj[u]:
                    candidates.append(v)
        if candidates:
            v = rng.choice(candidates)
            adj[u].append(v)
            adj[v].append(u)
            opened += 1

    # Canonical neighbor order (N, E, S, W) for deterministic BFS traversal
    for u in range(n):
        ur, uc = divmod(u, width)
        ordered = []
        for dr, dc in DIRS:
            nr, nc = ur + dr, uc + dc
            if 0 <= nr < height and 0 <= nc < width:
                v = idx(nr, nc)
                if v in adj[u]:
                    ordered.append(v)
        adj[u] = ordered

    # Pick start = top-left (0, 0) and goal = cell with maximum BFS distance in the far quadrant
    start = 0
    dist = [-1] * n
    dist[start] = 0
    q = deque([start])
    visit_order = []
    while q:
        u = q.popleft()
        visit_order.append(u)
        for v in adj[u]:
            if dist[v] == -1:
                dist[v] = dist[u] + 1
                q.append(v)

    # Prefer a cell in the bottom-right quadrant that is very late in BFS visit order (>= 88% explored)
    far_candidates = [
        u for u in visit_order[int(n * 0.88):]
        if (u // width) >= height // 2 and (u % width) >= width // 2
    ]
    goal = max(far_candidates, key=lambda u: dist[u]) if far_candidates else visit_order[-1]

    # Compute bitmask of open walls per cell: bit0=N, bit1=E, bit2=S, bit3=W
    open_masks = [0] * n
    for u in range(n):
        ur, uc = divmod(u, width)
        mask = 0
        for bit, (dr, dc) in enumerate(DIRS):
            nr, nc = ur + dr, uc + dc
            if 0 <= nr < height and 0 <= nc < width:
                if idx(nr, nc) in adj[u]:
                    mask |= (1 << bit)
        open_masks[u] = mask

    return {
        "width": width,
        "height": height,
        "count": n,
        "start": start,
        "goal": goal,
        "shortest_dist": dist[goal],
        "adj": adj,
        "open_masks": open_masks,
    }


def write_maze_txt(maze: dict, repeats: int, out_path: Path) -> None:
    lines = [f"{maze['count']} {maze['start']} {maze['goal']} {repeats}"]
    for row in maze["adj"]:
        if row:
            lines.append(f"{len(row)} " + " ".join(str(v) for v in row))
        else:
            lines.append("0")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    mazes_dir = root / "mazes"
    mazes_dir.mkdir(parents=True, exist_ok=True)

    meta = []
    for p in PRESETS:
        maze = generate_maze(p["width"], p["height"], p["seed"], p["braid"])
        txt_path = mazes_dir / f"maze_{p['id']}.txt"
        write_maze_txt(maze, p["repeats"], txt_path)
        meta.append({
            "id": p["id"],
            "label": p["label"],
            "width": p["width"],
            "height": p["height"],
            "count": maze["count"],
            "start": maze["start"],
            "goal": maze["goal"],
            "repeats": p["repeats"],
            "shortest_dist": maze["shortest_dist"],
            "open_masks": maze["open_masks"],
            "txt_file": str(txt_path.relative_to(root)),
        })
        print(
            f"Generated {p['id']:>5}: {maze['count']:4d} cells, start={maze['start']}, "
            f"goal={maze['goal']}, shortest_path={maze['shortest_dist'] + 1} cells, repeats={p['repeats']}"
        )

    (mazes_dir / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
