"""Epochs run and best validation loss per ensemble member, from training.log.

Handles both layouts: one training.log per member directory, or a single
training.log in the ensemble root with all members logged sequentially.

Usage: python ensemble_training_stats.py <ensemble_dir>
"""
import os
import re
import sys

EPOCH_RE = re.compile(
    r"Epoch (\d+)/(\d+) - Train loss: ([-+\deE.naninf]+), "
    r"Validation loss: ([-+\deE.naninf]+)")


def _member_index(path):
    m = re.search(r"ens(?:emble_)?(\d+)", os.path.basename(path))
    return int(m.group(1)) if m else 0


def _parse_runs(log_path):
    """Split a log into training runs (a new run starts at 'Epoch 1/')."""
    runs = []
    with open(log_path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            m = EPOCH_RE.search(line)
            if not m:
                continue
            epoch, val = int(m.group(1)), float(m.group(4))
            if epoch == 1 or not runs:
                runs.append([])
            runs[-1].append((epoch, val))
    return runs


def _summarize(run):
    best_epoch, best_val = min(run, key=lambda ev: ev[1])
    return {"epochs": run[-1][0], "best_epoch": best_epoch,
            "min_val_loss": best_val}


def _member_dirs(root):
    dirs = []
    for dp, dn, fn in os.walk(root):
        if dp != root and "model.pt" in fn:
            dirs.append(dp)
            dn[:] = []
    return sorted(dirs, key=_member_index)


def ensemble_training_stats(ensemble_dir):
    """Return {member_name: {"epochs", "best_epoch", "min_val_loss"}}.

    epochs: number of epochs run; min_val_loss: lowest validation loss and
    best_epoch the epoch where it occurred. Members are ordered by their
    ensemble index.
    """
    members = _member_dirs(ensemble_dir)
    names = [os.path.basename(d) for d in members]
    stats = {}

    own_logs = {d: os.path.join(d, "training.log") for d in members}
    if members and all(os.path.isfile(p) for p in own_logs.values()):
        for d, n in zip(members, names):
            runs = _parse_runs(own_logs[d])
            if runs:
                stats[n] = _summarize(runs[-1])
        return stats

    root_log = os.path.join(ensemble_dir, "training.log")
    if not os.path.isfile(root_log):
        raise FileNotFoundError(f"No training.log found in {ensemble_dir} or its members")
    runs = _parse_runs(root_log)
    if members and len(runs) != len(members):
        print(f"Warning: {len(runs)} runs in log but {len(members)} members",
              file=sys.stderr)
    if not members:
        names = [f"ensemble_{i}" for i in range(len(runs))]
    for n, run in zip(names, runs):
        stats[n] = _summarize(run)
    return stats


if __name__ == "__main__":
    res = ensemble_training_stats(sys.argv[1])
    print(f"{'member':35s} {'epochs':>6s} {'best_ep':>7s} {'min_val_loss':>13s}")
    for name, s in res.items():
        print(f"{name:35s} {s['epochs']:6d} {s['best_epoch']:7d} {s['min_val_loss']:13.6f}")
