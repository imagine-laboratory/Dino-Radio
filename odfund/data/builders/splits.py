"""Assign a leak-free train/val/test split by capture order, and audit it.

Why not the obvious thing
-------------------------
These frames are drone video. The first version of this script grouped frames by
correlating 64x36 thumbnails and split whole correlation-components. That was
wrong, and wrong in a way that hid itself: the thumbnail descriptor is not
translation invariant, so a 24 px pan (96% image overlap) drops its correlation
from 1.00 to 0.19 -- below any usable threshold. It linked duplicates and
near-static frames while being blind to the overlapping-but-panned frames that
make up most of the redundancy, and the leakage audit used the same descriptor,
so it certified its own blind spot. Measured result: 94% of test frames sat
within 2 capture positions of a train frame.

What actually works
-------------------
Recover capture order (archive mtime has 2 s resolution: 2558 distinct stamps
over 4908 frames), cut each capture session into contiguous blocks, assign whole
blocks, and **discard a buffer of frames at every boundary between blocks going
to different splits**. Phase correlation -- which *is* translation invariant --
puts the overlap at peak-to-noise 27.2 for adjacent frames, 11.1 at +5, and 3.9
at +20 against a 3.5 floor, so a 20-frame buffer is where overlap dies.

The block size trades eval diversity against wasted data: smaller blocks give
val/test more independent locations but create more boundaries, and each
cross-split boundary costs `buffer` frames. Both are reported.

A second audit still uses thumbnail correlation, for the one thing it is good
at: catching a near-duplicate pair that landed in different *sessions* (a
revisit of the same spot), which capture order cannot see.

Usage
-----
    python scripts/make_splits.py --h5 data/pineapple_960x544.h5
"""

from __future__ import annotations

import argparse
import json
import zipfile
from datetime import datetime
from pathlib import Path

import h5py
from odfund import paths
import numpy as np

SPLITS = ("train", "val", "test")
DROP = "drop"


def capture_order(image_ids: list[str], rgb_zip: str, session_gap_s: float):
    """-> (position, session) per frame, from archive mtimes."""
    with zipfile.ZipFile(rgb_zip) as zf:
        mtime = {
            info.filename.split("/")[-1][:-4]: datetime(*info.date_time).timestamp()
            for info in zf.infolist()
            if info.filename.endswith(".png")
        }
    missing = [i for i in image_ids if i not in mtime]
    if missing:
        raise SystemExit(f"{len(missing)} ids missing from {rgb_zip}, e.g. {missing[:3]}")

    ts = np.array([mtime[i] for i in image_ids])
    order = np.argsort(ts, kind="stable")
    pos = np.empty(len(ts), np.int64)
    pos[order] = np.arange(len(ts))
    session = np.zeros(len(ts), np.int64)
    session[order] = np.cumsum(np.r_[0, np.diff(ts[order]) > session_gap_s])
    return ts, pos, session


def make_blocks(pos: np.ndarray, session: np.ndarray, block_size: int) -> np.ndarray:
    """Contiguous runs of `block_size` frames within each session."""
    block = np.empty(len(pos), np.int64)
    nxt = 0
    for s in np.unique(session):
        idx = np.nonzero(session == s)[0]
        idx = idx[np.argsort(pos[idx])]
        for k in range(0, len(idx), block_size):
            block[idx[k:k + block_size]] = nxt
            nxt += 1
    return block


def assign_blocks(block, has_labels, fracs, rng):
    n, n_lab = len(block), int(has_labels.sum())
    target = {s: {"tot": fracs[s] * n, "lab": fracs[s] * n_lab} for s in SPLITS}
    have = {s: {"tot": 0, "lab": 0} for s in SPLITS}
    out = np.empty(n, dtype=object)

    for b in rng.permutation(np.unique(block)):
        m = block == b
        size, lab = int(m.sum()), int(has_labels[m].sum())

        def deficit(s):
            d = (target[s]["tot"] - have[s]["tot"]) / max(target[s]["tot"], 1)
            if target[s]["lab"] > 0:
                d += (target[s]["lab"] - have[s]["lab"]) / target[s]["lab"]
            return d

        hungry = [s for s in ("val", "test") if have[s]["tot"] < target[s]["tot"]]
        pick = max(hungry, key=deficit) if hungry else "train"
        out[m] = pick
        have[pick]["tot"] += size
        have[pick]["lab"] += lab
    return out


def apply_buffer(split, pos, session, buffer: int) -> np.ndarray:
    """Drop `buffer` frames before every change of split in capture order.

    Overlap between frames decays with capture distance, so independence is only
    guaranteed once the nearest cross-split neighbours are more than `buffer`
    positions apart. Dropping the last `buffer` frames of a block whose successor
    differs achieves exactly that.
    """
    split = split.copy()
    for s in np.unique(session):
        idx = np.nonzero(session == s)[0]
        idx = idx[np.argsort(pos[idx])]
        lab = split[idx]
        change = np.nonzero(lab[:-1] != lab[1:])[0]  # last index before a change
        for c in change:
            lo = max(0, c - buffer + 1)
            split[idx[lo:c + 1]] = DROP
    return split


def thumbnail_sim(thumbs: np.ndarray) -> np.ndarray:
    x = thumbs.reshape(len(thumbs), -1).astype(np.float32)
    x -= x.mean(1, keepdims=True)
    x /= x.std(1, keepdims=True) + 1e-6
    x /= np.linalg.norm(x, axis=1, keepdims=True) + 1e-12
    sim = x @ x.T
    np.fill_diagonal(sim, -1)
    return sim


def drop_revisits(split, sim, threshold: float) -> tuple[np.ndarray, int]:
    """Drop eval frames that look like a train frame from a different session.

    Capture order cannot catch these: the drone flew over the same patch again
    later, so the frames are far apart in time but show the same plants. They
    are dropped from val/test rather than moved to train -- moving one would put
    a train frame inside an eval block's capture range and reintroduce exactly
    the temporal leakage the buffer just removed.
    """
    split = split.copy()
    tr = np.nonzero(split == "train")[0]
    dropped = 0
    for other in ("val", "test"):
        ev = np.nonzero(split == other)[0]
        if not len(ev) or not len(tr):
            continue
        worst = sim[np.ix_(tr, ev)].max(axis=0)
        hit = ev[worst >= threshold]
        split[hit] = DROP
        dropped += len(hit)
    return split, dropped


def audit(split, pos, session, thumbs, rng) -> dict:
    """Temporal separation (the real check) plus a visual cross-session check."""
    res = {}
    tr = split == "train"
    for other in ("val", "test"):
        ev = split == other
        best = np.inf
        for s in np.unique(session):
            a = np.nonzero(tr & (session == s))[0]
            b = np.nonzero(ev & (session == s))[0]
            if len(a) and len(b):
                d = np.abs(pos[a][:, None] - pos[b][None, :]).min()
                best = min(best, int(d))
        res[f"min_capture_distance_train_{other}"] = None if best is np.inf else int(best)

    # what a frame-level random split would have given, for contrast
    keep = np.nonzero(split != DROP)[0]
    rnd = split[keep][rng.permutation(len(keep))]
    rtr = keep[rnd == "train"]
    rte = keep[rnd == "test"]
    best = np.inf
    for s in np.unique(session):
        a = rtr[session[rtr] == s]
        b = rte[session[rte] == s]
        if len(a) and len(b):
            best = min(best, int(np.abs(pos[a][:, None] - pos[b][None, :]).min()))
    res["min_capture_distance_random_split"] = None if best is np.inf else int(best)

    sim = thumbnail_sim(thumbs)
    for other in ("val", "test"):
        m = sim[np.ix_(split == "train", split == other)]
        res[f"max_thumbnail_sim_train_{other}"] = round(float(m.max()), 4)
        res[f"n_{other}_frames_with_train_sim_over_0.5"] = int((m.max(axis=0) >= 0.5).sum())
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--h5", type=Path, required=True)
    ap.add_argument("--rgb-zip", default=str(paths.path("data_dir") / "pineapple" / "FULL_VERTICAL_PINEAPPLE.zip"))
    ap.add_argument("--val-frac", type=float, default=0.10)
    ap.add_argument("--test-frac", type=float, default=0.10)
    ap.add_argument("--block-size", type=int, default=60,
                    help="frames per contiguous block; smaller = more diverse eval, more waste")
    ap.add_argument("--buffer", type=int, default=20,
                    help="frames discarded at each cross-split boundary (overlap dies by +20)")
    ap.add_argument("--session-gap", type=float, default=300.0)
    ap.add_argument("--dedup-threshold", type=float, default=0.5,
                    help="drop eval frames whose thumbnail matches a train frame this well "
                         "(catches cross-session revisits capture order cannot see)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--report", type=Path, default=paths.dataset("split_report.json"))
    args = ap.parse_args()

    fracs = {"train": 1 - args.val_frac - args.test_frac,
             "val": args.val_frac, "test": args.test_frac}
    rng = np.random.default_rng(args.seed)

    with h5py.File(args.h5, "r") as h5:
        image_ids = [s.decode() for s in h5["image_id"][:]]
        has_labels = h5["has_labels"][:]
        box_count = h5["box_count"][:]
        thumbs = h5["thumb"][:]

    ts, pos, session = capture_order(image_ids, args.rgb_zip, args.session_gap)
    print(f"{len(image_ids)} frames, {len(np.unique(session))} capture sessions, "
          f"{len(np.unique(ts))} distinct timestamps")

    block = make_blocks(pos, session, args.block_size)
    print(f"{len(np.unique(block))} blocks of <= {args.block_size} frames")

    split = assign_blocks(block, has_labels, fracs, rng)
    split = apply_buffer(split, pos, session, args.buffer)
    n_buffer = int((split == DROP).sum())

    sim = thumbnail_sim(thumbs)
    split, n_revisit = drop_revisits(split, sim, args.dedup_threshold)
    n_drop = int((split == DROP).sum())
    print(f"\nbuffer of {args.buffer} frames at each cross-split boundary "
          f"-> {n_buffer} frames dropped")
    print(f"cross-session revisits at thumbnail sim >= {args.dedup_threshold} "
          f"-> {n_revisit} more dropped from val/test")
    print(f"total dropped: {n_drop} ({n_drop / len(split):.1%})")

    print(f"\n  {'split':>6} {'frames':>7} {'%':>6} {'annot':>7} {'boxes':>7} {'blocks':>7} {'sessions':>9}")
    summary = {}
    for s in SPLITS + (DROP,):
        m = split == s
        summary[s] = {
            "frames": int(m.sum()),
            "frac": round(float(m.mean()), 4),
            "annotated": int(has_labels[m].sum()),
            "boxes": int(box_count[m].sum()),
            "blocks": int(len(np.unique(block[m]))) if m.any() else 0,
            "sessions": int(len(np.unique(session[m]))) if m.any() else 0,
        }
        d = summary[s]
        print(f"  {s:>6} {d['frames']:7d} {d['frac']:6.1%} {d['annotated']:7d} "
              f"{d['boxes']:7d} {d['blocks']:7d} {d['sessions']:9d}")

    a = audit(split, pos, session, thumbs, rng)
    print("\nleakage audit")
    print(f"  min capture distance train<->val : {a['min_capture_distance_train_val']}"
          f"  (must exceed {args.buffer})")
    print(f"  min capture distance train<->test: {a['min_capture_distance_train_test']}"
          f"  (must exceed {args.buffer})")
    print(f"  same, a frame-level RANDOM split : {a['min_capture_distance_random_split']}")
    print(f"  max thumbnail sim train<->test   : {a['max_thumbnail_sim_train_test']}"
          "   (cross-session revisit check)")
    print(f"  test frames w/ train thumb sim >= 0.5: "
          f"{a['n_test_frames_with_train_sim_over_0.5']}")

    ok = all(a[f"min_capture_distance_train_{s}"] > args.buffer for s in ("val", "test"))
    print(f"\n  VERDICT: {'PASS' if ok else 'FAIL -- buffer not respected'}")

    with h5py.File(args.h5, "a") as h5:
        for key in ("split", "group", "capture_pos", "session", "block"):
            if key in h5:
                del h5[key]
        h5.create_dataset("split", data=np.array(list(split), dtype="S5"))
        h5.create_dataset("group", data=block.astype(np.int32))
        h5.create_dataset("block", data=block.astype(np.int32))
        h5.create_dataset("capture_pos", data=pos.astype(np.int32))
        h5.create_dataset("session", data=session.astype(np.int32))
        h5.attrs["split_method"] = (
            f"blocked capture-order split: blocks of {args.block_size} frames within "
            f"a capture session, assigned whole, with {args.buffer} frames discarded "
            "at every cross-split boundary. Frames marked 'drop' belong to no split."
        )
        h5.attrs["split_buffer"] = args.buffer
        h5.attrs["split_block_size"] = args.block_size
        h5.attrs["split_seed"] = args.seed

    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps({
        "method": "blocked capture-order with buffer",
        "block_size": args.block_size, "buffer": args.buffer,
        "n_frames": len(split), "n_dropped": n_drop,
        "summary": summary, "audit": a, "pass": bool(ok),
        "test_image_ids": [i for i, s in zip(image_ids, split) if s == "test"],
        "val_image_ids": [i for i, s in zip(image_ids, split) if s == "val"],
    }, indent=2))
    print(f"wrote split into {args.h5} and a report to {args.report}")


if __name__ == "__main__":
    main()
