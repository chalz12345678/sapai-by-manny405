"""
Train a MaskablePPO agent in lobbies of 2 to 8 players (sapai.rl.lobby_env).

    python -m sapai.rl.lobby_train --out runs/lobby_token
    python -m sapai.rl.lobby_train --search --out runs/lobby_search

Two phases, switched automatically:

1. "bots": the other seats are random and greedy bots. Every --eval-every
   steps the agent plays --eval-games test games against lobbies of greedy
   bots and of random bots (1 to 7 opponents). Once it places well enough
   (--graduate-score and --graduate-wins against greedy bots,
   --graduate-random against random ones) in two tests running, it
   graduates: a milestone.
2. "selfplay": most seats are the agent's own earlier versions, saved into
   pool/ every --pool-every steps (newer ones more often), with a few greedy
   (--greedy-mix) and random (--random-mix) seats. The graduated model is the
   first reference; whenever the agent's place score in lobbies made only of
   the reference reaches --beat-score in two tests running, that is a
   milestone and the agent becomes the new reference.

Milestones are saved in milestones/ and listed in milestones.jsonl (see
sapai.rl.push_milestones). progress.csv has every test; state.json lets
--resume continue a run where it stopped.

--search trains the agent with the end of turn team order search
(sapai.rl.lobby_env.order_search); tests use it too.
"""

import argparse
import csv
import json
import os
import shutil
import time

import numpy as np
import torch as th
from sb3_contrib import MaskablePPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecMonitor

from sapai.rl.lobby_env import (
    GreedyBrain,
    LobbyEnv,
    ModelBrain,
    RandomBrain,
    SeatSampler,
    MAX_OPPONENTS,
)
from sapai.rl.policy import TokenMaskablePolicy


################################################################################
#### Test games
################################################################################


def play_lobbies(model, games, kind, search=False, reference=None, seed=0):
    """
    The agent plays `games` games, with 1 to 7 opponents in turn, against
    lobbies of one kind: "greedy", "random" or "reference" (the model
    `reference` in every other seat). Returns the mean place score (0 last,
    1 first), the share of games won, the battle win and loss rates and the
    mean number of turns.
    """
    import random

    env = LobbyEnv(search=search)
    scores, won, battles, results, turns = [], 0, 0, {0: 0, 1: 0, 2: 0}, []
    for g in range(games):
        n = 1 + g % MAX_OPPONENTS
        rng = random.Random(seed + g)
        if kind == "greedy":
            brains = [GreedyBrain(rng) for _ in range(n)]
        elif kind == "random":
            brains = [RandomBrain(rng) for _ in range(n)]
        else:
            brains = [ModelBrain(reference, "reference") for _ in range(n)]
        obs, _ = env.reset(seed=seed + g, options={"opponents": n, "brains": brains})
        while True:
            action, _ = model.predict(
                obs, action_masks=env.action_masks(), deterministic=True
            )
            obs, _, term, trunc, info = env.step(int(action))
            if "result" in info:
                results[info["result"]] += 1
                battles += 1
            if term or trunc:
                scores.append(info["place_score"])
                won += bool(info["game_won"])
                turns.append(info["turn"])
                break
    return {
        "score": round(float(np.mean(scores)), 4),
        "won": round(won / games, 4),
        "battle_won": round(results[0] / max(battles, 1), 4),
        "battle_lost": round(results[1] / max(battles, 1), 4),
        "turns": round(float(np.mean(turns)), 2),
    }


################################################################################
#### Training
################################################################################


def make_env(pool_dir, phase, search, seed, mix):
    def init():
        ### One thread per game process: in self-play every process runs the
        ###   opponents' models, and torch would otherwise use every core
        th.set_num_threads(1)
        sampler = SeatSampler(pool_dir, phase=phase, **mix)
        env = LobbyEnv(sampler, search=search)
        env.reset(seed=seed)
        return env

    return init


class LobbyCallback(BaseCallback):
    def __init__(self, args, vec_env, state, verbose=1):
        super().__init__(verbose)
        self.args = args
        self.vec_env = vec_env
        self.state = state
        self.out = args.out
        self.pool_dir = os.path.join(args.out, "pool")
        self.start = time.time()
        self.csv_path = os.path.join(args.out, "progress.csv")
        self.episode_rewards = []
        self.reference = None
        if state.get("reference"):
            self.reference = MaskablePPO.load(state["reference"], device="cpu")

    ############################################################################
    #### State
    ############################################################################

    def save_state(self):
        tmp = os.path.join(self.out, "state.json.tmp")
        with open(tmp, "w") as f:
            json.dump(self.state, f, indent=2)
        os.replace(tmp, os.path.join(self.out, "state.json"))

    def log(self, msg):
        if self.verbose:
            print(
                f"[{self.num_timesteps} steps, {(time.time() - self.start) / 60:.0f} min] {msg}",
                flush=True,
            )

    def _on_training_start(self):
        self.next_eval = self.num_timesteps + self.args.eval_every
        self.next_pool = self.num_timesteps + self.args.pool_every

    def _on_step(self):
        for info in self.locals.get("infos", []):
            if "episode" in info:
                self.episode_rewards.append(info["episode"]["r"])
        if self.state["phase"] == "selfplay" and self.num_timesteps >= self.next_pool:
            self.next_pool = self.num_timesteps + self.args.pool_every
            self.add_to_pool()
        if self.num_timesteps >= self.next_eval:
            self.next_eval += self.args.eval_every
            self.evaluate()
        return True

    ############################################################################
    #### Pool and milestones
    ############################################################################

    def save_model(self, path):
        tmp = path + ".saving.zip"
        self.model.save(tmp)
        os.replace(tmp, path)

    def add_to_pool(self):
        os.makedirs(self.pool_dir, exist_ok=True)
        self.save_model(os.path.join(self.pool_dir, f"step_{self.num_timesteps}.zip"))
        pool = sorted(
            (
                os.path.join(self.pool_dir, x)
                for x in os.listdir(self.pool_dir)
                if x.endswith(".zip")
            ),
            key=os.path.getmtime,
        )
        for old in pool[: max(0, len(pool) - self.args.pool_size)]:
            os.remove(old)

    def milestone(self, kind, metrics, note):
        folder = os.path.join(self.out, "milestones")
        os.makedirs(folder, exist_ok=True)
        path = os.path.join(folder, f"{kind}_{self.num_timesteps}.zip")
        self.save_model(path)
        entry = {
            "kind": kind,
            "steps": self.num_timesteps,
            "minutes": round(
                (time.time() - self.start) / 60 + self.state.get("minutes_before", 0), 1
            ),
            "generation": self.state.get("generation", 0),
            "note": note,
            "metrics": metrics,
            "model": path,
            "time": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()),
        }
        with open(os.path.join(self.out, "milestones.jsonl"), "a") as f:
            f.write(json.dumps(entry) + "\n")
        self.log(f"MILESTONE {kind}: {note}")
        return path

    ############################################################################
    #### Tests
    ############################################################################

    def evaluate(self):
        a = self.args
        m = {
            "greedy": play_lobbies(
                self.model, a.eval_games, "greedy", a.search, seed=1_000_000
            )
        }
        if self.state["phase"] == "bots":
            m["random"] = play_lobbies(
                self.model, a.eval_games // 2, "random", a.search, seed=2_000_000
            )
        elif self.reference is not None:
            m["reference"] = play_lobbies(
                self.model,
                a.eval_games,
                "reference",
                a.search,
                self.reference,
                seed=3_000_000,
            )
        train_reward = (
            float(np.mean(self.episode_rewards[-300:]))
            if self.episode_rewards
            else float("nan")
        )
        row = {
            "timesteps": self.num_timesteps,
            "minutes": round((time.time() - self.start) / 60, 1),
            "phase": self.state["phase"],
            "generation": self.state.get("generation", 0),
            "train_reward": round(train_reward, 3),
        }
        for kind in ("greedy", "random", "reference"):
            for k in ("score", "won", "battle_won", "battle_lost", "turns"):
                row[f"{kind}_{k}"] = m.get(kind, {}).get(k, "")
        new = not os.path.exists(self.csv_path)
        with open(self.csv_path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            if new:
                w.writeheader()
            w.writerow(row)
        self.save_model(os.path.join(self.out, "latest_model.zip"))
        parts = [
            f"{k}: place score {v['score']:.3f}, won {v['won']:.0%}, battles won {v['battle_won']:.0%}"
            for k, v in m.items()
        ]
        self.log(
            f"[{self.state['phase']}, train reward {train_reward:.2f}] "
            + " | ".join(parts)
        )

        if self.state["phase"] == "bots":
            g, r = m["greedy"], m["random"]
            good = (
                g["score"] >= a.graduate_score
                and g["won"] >= a.graduate_wins
                and r["score"] >= a.graduate_random
            )
            self.state["streak"] = self.state.get("streak", 0) + 1 if good else 0
            forced = self.num_timesteps >= a.max_bot_steps
            if self.state["streak"] >= 2 or forced:
                note = (
                    f"beats the bots: place score {g['score']:.2f} and {g['won']:.0%} of games won against greedy lobbies, "
                    f"place score {r['score']:.2f} against random lobbies"
                )
                if forced and self.state["streak"] < 2:
                    note = (
                        "moved on to self-play after the step limit, without meeting the bar: "
                        + note
                    )
                path = self.milestone("graduated", m, note)
                self.graduate(path)
        elif "reference" in m:
            s = m["reference"]["score"]
            self.state["streak"] = (
                self.state.get("streak", 0) + 1 if s >= a.beat_score else 0
            )
            if self.state["streak"] >= 2:
                gen = self.state.get("generation", 0) + 1
                self.state["generation"] = gen
                path = self.milestone(
                    f"generation{gen}",
                    m,
                    f"generation {gen}: place score {s:.2f} in lobbies of generation {gen - 1}"
                    + f" ({m['reference']['won']:.0%} won); against greedy lobbies {m['greedy']['score']:.2f}",
                )
                self.set_reference(path)
        self.save_state()

    def graduate(self, path):
        self.state["phase"] = "selfplay"
        self.state["streak"] = 0
        self.state["generation"] = 0
        self.state["graduated_at"] = self.num_timesteps
        os.makedirs(self.pool_dir, exist_ok=True)
        shutil.copy2(path, os.path.join(self.pool_dir, os.path.basename(path)))
        self.set_reference(path)
        self.vec_env.env_method("set_phase", "selfplay")
        self.next_pool = self.num_timesteps + self.args.pool_every

    def set_reference(self, path):
        ref = os.path.join(self.out, "reference.zip")
        shutil.copy2(path, ref)
        self.state["reference"] = ref
        self.state["streak"] = 0
        self.reference = MaskablePPO.load(ref, device="cpu")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.strip().split("\n")[0])
    p.add_argument("--out", default="runs/lobby_token")
    p.add_argument(
        "--search", action="store_true", help="train with the team order search"
    )
    p.add_argument("--resume", action="store_true", help="continue the run in --out")
    p.add_argument("--timesteps", type=int, default=500_000_000)
    p.add_argument("--n-envs", type=int, default=2)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--eval-every", type=int, default=200_000)
    p.add_argument("--eval-games", type=int, default=140)
    p.add_argument("--pool-every", type=int, default=200_000)
    p.add_argument("--pool-size", type=int, default=20)
    p.add_argument(
        "--greedy-share",
        type=float,
        default=0.6,
        help="share of greedy (not random) bots in the bots phase",
    )
    p.add_argument("--greedy-mix", type=float, default=0.10)
    p.add_argument(
        "--recent-weight",
        type=float,
        default=2.0,
        help="self-play: the k-th oldest pool model is picked with weight"
        + " k ** this (0: all equally)",
    )
    p.add_argument("--random-mix", type=float, default=0.05)
    p.add_argument("--graduate-score", type=float, default=0.80)
    p.add_argument("--graduate-wins", type=float, default=0.50)
    p.add_argument("--graduate-random", type=float, default=0.90)
    p.add_argument("--max-bot-steps", type=int, default=30_000_000)
    p.add_argument("--beat-score", type=float, default=0.70)
    p.add_argument("--n-steps", type=int, default=512)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--learning-rate", type=float, default=2e-4)
    p.add_argument("--ent-coef", type=float, default=0.01)
    p.add_argument(
        "--target-kl",
        type=float,
        default=0.015,
        help="stop each update early once the policy moves this far (the"
        + " setting the stable 1v1 runs used; 0: no limit)",
    )
    p.add_argument("--gamma", type=float, default=0.995)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)

    os.makedirs(args.out, exist_ok=True)
    th.set_num_threads(args.threads)
    state_path = os.path.join(args.out, "state.json")
    state = {"phase": "bots", "streak": 0, "generation": 0}
    if args.resume and os.path.exists(state_path):
        with open(state_path) as f:
            state = json.load(f)
    with open(os.path.join(args.out, "args.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    pool_dir = os.path.join(args.out, "pool")
    mix = {
        "greedy_share": args.greedy_share,
        "greedy_mix": args.greedy_mix,
        "random_mix": args.random_mix,
        "recent_weight": args.recent_weight,
    }
    fns = [
        make_env(pool_dir, state["phase"], args.search, args.seed * 1000 + i, mix)
        for i in range(args.n_envs)
    ]
    vec_env = VecMonitor((SubprocVecEnv if args.n_envs > 1 else DummyVecEnv)(fns))

    common = dict(
        n_steps=args.n_steps,
        batch_size=args.batch_size,
        n_epochs=5,
        learning_rate=args.learning_rate,
        gamma=args.gamma,
        gae_lambda=0.95,
        ent_coef=args.ent_coef,
        clip_range=0.2,
        target_kl=args.target_kl or None,
        seed=args.seed,
        device="cpu",
        verbose=0,
    )
    latest = os.path.join(args.out, "latest_model.zip")
    if args.resume and os.path.exists(latest):
        model = MaskablePPO.load(latest, env=vec_env, device="cpu")
        ### --learning-rate applies to a resumed run too (it is saved with the
        ###   model otherwise)
        model.learning_rate = args.learning_rate
        model._setup_lr_schedule()
        model.target_kl = args.target_kl or None
        print(
            f"Resuming from {latest} at {model.num_timesteps} steps, phase {state['phase']},"
            + f" learning rate {args.learning_rate:g}",
            flush=True,
        )
    else:
        model = MaskablePPO(
            TokenMaskablePolicy,
            vec_env,
            policy_kwargs={"d_model": 128, "n_heads": 4, "n_layers": 2},
            **common,
        )
    n_params = sum(x.numel() for x in model.policy.parameters())
    print(
        f"lobby token policy{' with search' if args.search else ''}: {n_params} parameters",
        flush=True,
    )
    callback = LobbyCallback(args, vec_env, state)
    model.learn(
        total_timesteps=args.timesteps,
        callback=callback,
        reset_num_timesteps=not args.resume,
    )
    vec_env.close()


if __name__ == "__main__":
    main()
