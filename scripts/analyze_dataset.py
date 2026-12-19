"""Reproduce the dataset numbers quoted in docs/WHY_IT_FAILED.md.

    ../analysis_venv/bin/python scripts/analyze_dataset.py [dataset_root]

Needs pandas, pyarrow and numpy (not part of requirements-sim.txt).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

try:
    import numpy as np
    import pandas as pd
except ImportError as exc:  # pragma: no cover
    raise SystemExit(f"scripts/analyze_dataset.py needs pandas, pyarrow and numpy: {exc}")

DEFAULT_ROOT = Path(__file__).resolve().parents[1] / "outputs" / "lego_block_dataset_v2"
LAGS = range(20)


def load(root: Path):
    info = json.loads((root / "meta" / "info.json").read_text())
    stats = json.loads((root / "meta" / "stats.json").read_text())
    data = pd.concat([pd.read_parquet(p) for p in sorted((root / "data").glob("*/*.parquet"))], ignore_index=True)
    eps = pd.concat([pd.read_parquet(p) for p in sorted((root / "meta" / "episodes").glob("*/*.parquet"))], ignore_index=True)
    return info, stats, data, eps


def main() -> int:
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_ROOT
    if not (root / "meta" / "info.json").exists():
        raise SystemExit(f"dataset not found: {root}")
    info, stats, data, eps = load(root)
    names = info["features"]["action"]["names"]
    act = np.stack(data["action"].to_numpy()).astype(np.float64)
    st = np.stack(data["observation.state"].to_numpy()).astype(np.float64)
    ep = data["episode_index"].to_numpy()

    lengths = eps.sort_values("episode_index")["length"].to_numpy()
    print("== size ==")
    print(f"fps={info['fps']} episodes={info['total_episodes']} frames={info['total_frames']} (parquet rows {len(data)}) tasks={info['total_tasks']}")
    print(f"episode lengths: {lengths.tolist()} min={lengths.min()} max={lengths.max()} "
          f"({lengths.min() / info['fps']:.1f}s to {lengths.max() / info['fps']:.1f}s)")
    print(f"robot_type={info['robot_type']} cameras={[k for k in info['features'] if k.startswith('observation.images')]}")
    print(f"500 steps x batch 4 = 2000 samples = {2000 / info['total_frames']:.2f} epochs of {info['total_frames']} frames")

    print("\n== per-joint range (action | state) ==")
    for j, n in enumerate(names):
        print(f"{n:18s} action min={act[:, j].min():8.2f} max={act[:, j].max():8.2f} std={act[:, j].std():6.2f}"
              f" | state min={st[:, j].min():8.2f} max={st[:, j].max():8.2f} std={st[:, j].std():6.2f}")
    print("stats.json action std:", np.round(stats["action"]["std"], 3).tolist())
    print("stats.json state  std:", np.round(stats["observation.state"]["std"], 3).tolist())

    print("\n== state quantization ==")
    print("state values all integers:", bool(np.all(st == np.round(st))))

    print("\n== mean |action[t] - state[t+lag]| within episodes ==")
    print("lag " + " ".join(f"{n[:10]:>10s}" for n in names))
    best = {}
    for lag in LAGS:
        vals = []
        for j in range(4):
            d = []
            for e in np.unique(ep):
                m = ep == e
                a, s = act[m, j], st[m, j]
                d.append(np.abs(a[: len(a) - lag] - s[lag:]))
            vals.append(np.concatenate(d).mean())
        print(f"{lag:3d} " + " ".join(f"{v:10.2f}" for v in vals))
        for j, v in enumerate(vals):
            if j not in best or v < best[j][1]:
                best[j] = (lag, v)
    print("best lag per joint:", {names[j]: best[j][0] for j in best})

    print("\n== wrist_roll detail ==")
    w_a, w_s = act[:, 2], st[:, 2]
    print(f"wrist state value counts: {dict(zip(*[x.tolist() for x in np.unique(w_s, return_counts=True)]))}")
    print(f"wrist action mean={w_a.mean():.3f} state mean={w_s.mean():.3f} mean(a-s)={np.mean(w_a - w_s):.3f}")
    print(f"corr(wrist action, wrist state)={np.corrcoef(w_a, w_s)[0, 1]:.3f}")

    print("\n== repeated rows (consecutive, same episode) ==")
    same_ep = ep[1:] == ep[:-1]
    for label, arr in (("action", act), ("state", st)):
        same = np.all(arr[1:] == arr[:-1], axis=1) & same_ep
        print(f"identical consecutive {label} rows: {same.sum() / same_ep.sum():.1%}")

    print("\n== gripper ==")
    g = act[:, 3]
    vals, counts = np.unique(np.round(g, 3), return_counts=True)
    order = np.argsort(-counts)[:6]
    print("most common gripper action values:", {float(vals[i]): int(counts[i]) for i in order}, f"of {len(vals)} unique")
    print(f"gripper state max={st[:, 3].max():.1f}; mean |a-s| gripper lag0={np.abs(act[:, 3] - st[:, 3]).mean():.2f}")

    print("\n== episode start/end states [base, shoulder, wrist, gripper] ==")
    for e in np.unique(ep):
        m = np.where(ep == e)[0]
        print(f"ep{e}: start={st[m[0]].tolist()} end={st[m[-1]].tolist()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
