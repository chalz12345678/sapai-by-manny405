"""
Watch lobby training runs and push their milestones to git.

    python -m sapai.rl.push_milestones runs/lobby_token:lobby_token \\
        runs/lobby_search:lobby_token_search --branch claude/sapai-dev

Each RUN:NAME pair is a run folder (sapai.rl.lobby_train --out) and the name
its models are published under. Whenever a run adds a milestone to its
milestones.jsonl, the milestone's model is copied to models/lobby/NAME.zip
(replacing the previous one; git history keeps them all), its progress to
models/lobby/NAME_progress.csv, models/lobby/README.md lists every
milestone so far, and that folder alone is committed and pushed.
"""

import argparse
import json
import os
import shutil
import subprocess
import time

TRAILER = (
    "\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n"
    "Claude-Session: https://claude.ai/code/session_0161F1ksBeaSKxHLkpMCkf5u"
)


def read_milestones(run):
    path = os.path.join(run, "milestones.jsonl")
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def total_minutes(run):
    """
    Training minutes up to each logged step, counted across restarts (each
    resumed run starts its clock at 0): {steps: total minutes}
    """
    import csv

    path = os.path.join(run, "progress.csv")
    out, offset, last = {}, 0.0, 0.0
    if not os.path.exists(path):
        return out
    with open(path) as f:
        for row in csv.DictReader(f):
            minutes = float(row["minutes"])
            if minutes < last:
                offset += last
            last = minutes
            out[int(row["timesteps"])] = offset + minutes
    return out


def readme(runs):
    lines = [
        "# Lobby models",
        "",
        "Trained from scratch by `sapai.rl.lobby_train` in lobbies of 2 to 8",
        "players (1 to 7 opponents, round robin, 6 lives each), seeing every",
        "other player's last team. First against random and greedy bots until",
        "they place well enough (graduated), then in self-play against their own",
        "earlier versions with a few greedy and random players mixed in. Each",
        "generation is a model that placed at least 0.70 (1 is first, 0 last) in",
        "lobbies made only of the generation before, in two tests running.",
        "",
        "`NAME.zip` is the newest milestone of each model (older ones are in",
        "git history); load with `MaskablePPO.load`. `lobby_token_search` uses the",
        "end of turn team order search (`sapai.rl.lobby_env.order_search`) when",
        "it plays.",
        "",
        "| Model | Milestone | Steps | Hours | vs greedy lobbies | vs previous generation | When |",
        "|---|---|---|---|---|---|---|",
    ]
    for run, name in runs:
        clock = total_minutes(run)
        for m in read_milestones(run):
            minutes = clock.get(m["steps"], m["minutes"])
            g = m["metrics"].get("greedy", {})
            r = m["metrics"].get("reference", {})
            vs_ref = f"{r['score']:.2f} ({r['won']:.0%} won)" if r else "-"
            lines.append(
                f"| {name} | {m['kind']} | {m['steps']:,} | {minutes / 60:.1f} |"
                + f" {g.get('score', 0):.2f} ({g.get('won', 0):.0%} won) | {vs_ref} | {m['time']} |"
            )
    lines.append("")
    lines.append(
        "Place score: the agent's place from 0 (last) to 1 (first), averaged over test games with 1 to 7 opponents."
    )
    return "\n".join(lines) + "\n"


def git(*args, check=True):
    return subprocess.run(["git", *args], check=check, capture_output=True, text=True)


def push(branch, tries=4):
    for k in range(tries):
        r = git("push", "-q", "origin", branch, check=False)
        if r.returncode == 0:
            return True
        time.sleep(2 ** (k + 1))
    return False


def once(runs, branch, dry_run=False):
    out_dir = os.path.join("models", "lobby")
    os.makedirs(out_dir, exist_ok=True)
    pushed_any = False
    for run, name in runs:
        done_path = os.path.join(run, "pushed.json")
        done = json.load(open(done_path)) if os.path.exists(done_path) else 0
        ms = read_milestones(run)
        if len(ms) <= done:
            continue
        latest = ms[-1]
        if not os.path.exists(latest["model"]):
            continue
        shutil.copyfile(latest["model"], os.path.join(out_dir, f"{name}.zip"))
        progress = os.path.join(run, "progress.csv")
        if os.path.exists(progress):
            shutil.copyfile(progress, os.path.join(out_dir, f"{name}_progress.csv"))
        with open(os.path.join(out_dir, "README.md"), "w") as f:
            f.write(readme(runs))
        msg = (
            f"{name}: {latest['kind']} at {latest['steps']:,} steps\n\n{latest['note']}"
            + TRAILER
        )
        if dry_run:
            print("would commit:", msg.splitlines()[0])
        else:
            git("add", out_dir)
            r = git("commit", "-q", "-m", msg, "--", out_dir, check=False)
            if r.returncode != 0 and "nothing to commit" not in (r.stdout + r.stderr):
                print("commit failed:", r.stderr.strip(), flush=True)
                continue
            if not push(branch):
                print("push failed; will retry", flush=True)
                continue
        with open(done_path, "w") as f:
            json.dump(len(ms), f)
        print(f"pushed {name} {latest['kind']} ({latest['steps']:,} steps)", flush=True)
        pushed_any = True
    return pushed_any


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.strip().split("\n")[0])
    p.add_argument("runs", nargs="+", help="RUN_FOLDER:NAME")
    p.add_argument("--branch", default="claude/sapai-dev")
    p.add_argument("--every", type=float, default=120, help="seconds between checks")
    p.add_argument("--once", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(argv)
    runs = [tuple(x.split(":", 1)) for x in args.runs]
    while True:
        try:
            once(runs, args.branch, args.dry_run)
        except Exception as e:
            print("error:", e, flush=True)
        if args.once:
            return
        time.sleep(args.every)


if __name__ == "__main__":
    main()
