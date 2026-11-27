"""
Gymnasium environment for a lobby (sapai.lobby): the agent against 1 to 7
other players, who meet round robin, each with 6 lives.

One episode is one game. One step is one shop action. Ending the turn lets
every other player shop, then all battle (sapai.lobby.Lobby.battle). The
episode ends when the agent is out or wins (the last one left), or after
max_turns.

Observation
-----------
The agent's own state as in sapai.rl.env (BASE_OBS_SIZE: team, shop and
global tokens), then one block for each of up to 7 other players:
    5 team tokens:  the team they entered their last battle with, laid out
                    like the agent's team tokens (empty before turn 2)
    8 numbers:      seat taken, still in, lives, wins, team seen, battled the
                    agent last turn, never battled the agent, turns since
                    they last battled the agent
and 3 lobby numbers: players at the start, players still in (both out of
7 others), and a constant 1. Everything here is something a player knows in
the real game. Seats are in a random order each game.

Rewards
-------
+1 for each battle the agent wins, -1 for each it loses, and at the end
place_bonus * (2 * score - 1), where score is the agent's place from 0
(last) to 1 (first): +5 for first, -5 for last by default.

Other players
-------------
Each seat is shopped for by a "brain": RandomBrain, GreedyBrain or
ModelBrain (a saved model; seats with models shop in batches). A seat
sampler picks the brains each game: SeatSampler's "bots" phase uses random
and greedy bots, its "selfplay" phase mostly the agent's own saved versions.

Search
------
With search=True the agent's team order is chosen at the end of each turn by
order_search(). The agent doesn't know which team it will meet, so it builds
a probability cloud of the next battle (opponent_cloud): each other player's
chance of being the next opponent (the longer since they met, the likelier),
times what that player's team could be next turn (its last team, and guesses
at it after shopping). Rearrangements of the team are played against draws
from that cloud, and the best order is kept.
"""

import glob
import os
import random

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from sapai.battle import Battle
from sapai.lobby import NEVER, Lobby
from sapai.rl.env import (
    BASE_OBS_SIZE,
    END_TURN,
    MAX_TEAM,
    N_ACTIONS,
    TEAM_TOKEN,
    action_mask,
    apply_action,
    encode,
    encode_pet,
    team_pets,
)
from sapai.player import Player
from sapai.rl.opponents import GreedyBot, RandomBot
from sapai.teams import Team

MAX_OPPONENTS = 7
OPP_GLOBAL = 8
OPP_BLOCK = MAX_TEAM * TEAM_TOKEN + OPP_GLOBAL
LOBBY_GLOBAL = 3
LOBBY_OBS_SIZE = BASE_OBS_SIZE + MAX_OPPONENTS * OPP_BLOCK + LOBBY_GLOBAL
MAX_TURNS = 40


################################################################################
#### Observation
################################################################################


def encode_others(view, order=None):
    """The part of the observation after the agent's own state (it does not
    change while the agent shops, so it is built once a turn)"""
    out = np.zeros(LOBBY_OBS_SIZE - BASE_OBS_SIZE, dtype=np.float32)
    others = view["others"]
    if order is not None:
        others = [others[k] for k in order]
    for k, o in enumerate(others[:MAX_OPPONENTS]):
        start = k * OPP_BLOCK
        team = o["last_team"]
        if team is not None:
            pets = [slot.pet for slot in team if not slot.empty][:MAX_TEAM]
            for j, pet in enumerate(pets):
                s = start + j * TEAM_TOKEN
                encode_pet(out[s : s + TEAM_TOKEN], pet)
        g = out[start + MAX_TEAM * TEAM_TOKEN : start + OPP_BLOCK]
        since = o["since_met"]
        g[0] = 1.0
        g[1] = float(o["alive"])
        g[2] = max(o["lives"], 0) / 10
        g[3] = min(o["wins"], 10) / 10
        g[4] = float(team is not None)
        g[5] = float(o["met_last_turn"])
        g[6] = float(since is None)
        g[7] = 1.0 if since is None else min(since, 10) / 10
    tail = out[MAX_OPPONENTS * OPP_BLOCK :]
    tail[0] = len(view["others"]) / MAX_OPPONENTS
    tail[1] = sum(o["alive"] for o in view["others"]) / MAX_OPPONENTS
    tail[2] = 1.0
    return out


def encode_lobby(view, others_part, actions_this_turn=0, max_turns=MAX_TURNS):
    obs = np.empty(LOBBY_OBS_SIZE, dtype=np.float32)
    obs[:BASE_OBS_SIZE] = encode(
        view["player"], actions_this_turn, view["last_result"], max_turns, view["wins"]
    )
    obs[BASE_OBS_SIZE:] = others_part
    return obs


################################################################################
#### Brains: who shops for the other seats
################################################################################


class RandomBrain:
    name = "random"

    def __init__(self, rng):
        self.bot = RandomBot(rng)

    def shop(self, player):
        self.bot.shop(player)


class GreedyBrain:
    name = "greedy"

    def __init__(self, rng):
        self.bot = GreedyBot(rng)

    def shop(self, player):
        self.bot.shop(player)


class ModelBrain:
    """A saved model; seats with model brains shop together, in batches"""

    def __init__(self, model, name="model", deterministic=False):
        self.model = model
        self.name = name
        self.deterministic = deterministic


def shop_with_models(lobby, seats, max_actions=30):
    """
    Shop for every seat in seats (seat -> ModelBrain) at once: each step,
    one batched prediction per model for all seats still shopping
    """
    views = {i: lobby.view(i) for i in seats}
    orders = {i: list(range(len(views[i]["others"]))) for i in seats}
    for i in seats:
        random.Random(i * 7919 + lobby.turn).shuffle(orders[i])
    others = {i: encode_others(views[i], orders[i]) for i in seats}
    active = list(seats)
    for step in range(max_actions - 1):
        if not active:
            break
        by_model = {}
        for i in active:
            by_model.setdefault(id(seats[i].model), []).append(i)
        still = []
        for group in by_model.values():
            brain = seats[group[0]]
            obs = np.stack([encode_lobby(views[i], others[i], step) for i in group])
            masks = np.stack([action_mask(lobby.players[i]) for i in group])
            actions, _ = brain.model.predict(
                obs, action_masks=masks, deterministic=brain.deterministic
            )
            for i, a in zip(group, np.atleast_1d(actions)):
                a = int(a)
                if a == END_TURN:
                    continue
                try:
                    apply_action(lobby.players[i], a)
                except Exception:
                    pass
                still.append(i)
        active = still
    for i in seats:
        lobby.players[i].team.move_forward()


class SeatSampler:
    """
    Picks the brains for the other seats each game.
      phase "bots":     random and greedy bots (greedy_share of them greedy)
      phase "selfplay": saved models from pool_dir (newer ones more often),
                        with greedy_mix greedy and random_mix random seats
    Loaded models are cached; all seats with the same model share it.
    """

    def __init__(
        self,
        pool_dir=None,
        phase="bots",
        greedy_share=0.6,
        greedy_mix=0.1,
        random_mix=0.05,
        recent_weight=2.0,
        max_cached=6,
        extra_models=(),
    ):
        self.pool_dir = pool_dir
        self.phase = phase
        self.greedy_share = greedy_share
        self.greedy_mix = greedy_mix
        self.random_mix = random_mix
        self.recent_weight = recent_weight
        self.max_cached = max_cached
        self.extra_models = list(extra_models)
        self.cache = {}

    def models(self):
        paths = list(self.extra_models)
        if self.pool_dir and os.path.isdir(self.pool_dir):
            paths += sorted(
                glob.glob(os.path.join(self.pool_dir, "*.zip")), key=os.path.getmtime
            )
        return paths

    def load(self, path):
        from sb3_contrib import MaskablePPO

        if path not in self.cache:
            if len(self.cache) >= self.max_cached:
                self.cache.pop(next(iter(self.cache)))
            self.cache[path] = MaskablePPO.load(path, device="cpu")
        return self.cache[path]

    def brains(self, n, rng):
        out = []
        paths = self.models() if self.phase == "selfplay" else []
        weights = [(k + 1) ** self.recent_weight for k in range(len(paths))]
        for _ in range(n):
            r = rng.random()
            if self.phase == "bots" or not paths:
                out.append(
                    GreedyBrain(rng) if r < self.greedy_share else RandomBrain(rng)
                )
            elif r < self.greedy_mix:
                out.append(GreedyBrain(rng))
            elif r < self.greedy_mix + self.random_mix:
                out.append(RandomBrain(rng))
            else:
                path = rng.choices(paths, weights=weights)[0]
                try:
                    out.append(ModelBrain(self.load(path), os.path.basename(path)))
                except Exception:
                    ### A model being written right now cannot be read yet
                    out.append(GreedyBrain(rng))
        return out


def shop_all(lobby, brains, skip=()):
    """Every seat still in shops with its brain (seats in skip are left out)"""
    models = {}
    for i, brain in enumerate(brains):
        if brain is None or i in skip or not lobby.alive[i]:
            continue
        if isinstance(brain, ModelBrain):
            models[i] = brain
        else:
            try:
                brain.shop(lobby.players[i])
            except Exception:
                pass
    if models:
        shop_with_models(lobby, models)


################################################################################
#### Search over the team order
################################################################################


def _team(pets_state, order):
    t = Team.from_state(pets_state)
    pets = [s.pet for s in t if not s.empty]
    return Team([pets[k] for k in order])


def next_opponent_odds(view):
    """
    How likely each other player still in is to be the next opponent, as the
    agent can judge it: players it has gone longest without meeting are more
    likely (never met: most likely), but it is never certain. Returns
    [(probability, other)] for the players whose last team is known.
    """
    known = [
        o
        for o in view["others"]
        if o["alive"]
        and o["last_team"] is not None
        and any(not slot.empty for slot in o["last_team"])
    ]
    if not known:
        return []
    met = [o["since_met"] for o in known if o["since_met"] is not None]
    longest = max(met, default=0)
    weights = np.array(
        [
            float(o["since_met"] if o["since_met"] is not None else longest + 2)
            for o in known
        ]
    )
    weights = weights**2
    return list(zip(weights / weights.sum(), known))


def possible_teams(other, turn, rng, shopped=2):
    """
    What another player's team could be next turn: its last team as it was,
    and `shopped` guesses at it after a shop turn (a greedy bot shopping for
    it with a fresh shop and 10 gold)
    """
    from sapai.shop import Shop

    out = [other["last_team"]]
    state = other["last_team"].state
    for _ in range(shopped):
        p = Player(shop=Shop(turn=turn), team=Team.from_state(state), turn=turn)
        for slot in p.team:
            if not slot.empty:
                slot._pet.shop = p.shop
                slot._pet.player = p
        try:
            GreedyBot(rng).shop(p)
            p.team.move_forward()
            out.append(Team.from_state(p.team.state))
        except Exception:
            pass
    return out


def opponent_cloud(view, rng, opponents=3, shopped=2):
    """
    The probability cloud of the next battle: [(probability, team)] over the
    `opponents` most likely next opponents and what each of their teams could
    be next turn (possible_teams), each guess equally likely
    """
    odds = sorted(next_opponent_odds(view), key=lambda x: -x[0])[:opponents]
    total = sum(p for p, _ in odds)
    cloud = []
    for p, other in odds:
        teams = possible_teams(other, view["turn"], rng, shopped)
        cloud += [(p / total / len(teams), t) for t in teams]
    return cloud


def order_search(player, view, draws=4, rounds=2, seed=0, cloud=None):
    """
    Rearrange player's team for the coming battle. The next opponent is not
    known, so the order is scored against the probability cloud of what the
    next battle could be (opponent_cloud): `draws` teams are drawn from it by
    their probability, and every order is played against the same draws with
    the same random numbers. The current order and every swap of two pets
    are tried, then again from the best (rounds times); a different order is
    kept only if it scores better. Returns the order chosen (indexes into the
    current team, front first).
    """
    pets = team_pets(player)
    n = len(pets)
    if n < 2:
        return list(range(n))
    saved = np.random.get_state()
    try:
        rng = random.Random(seed)
        np.random.seed(seed)
        if cloud is None:
            cloud = opponent_cloud(view, rng)
        if not cloud:
            return list(range(n))
        probs = np.array([p for p, _ in cloud])
        picks = np.random.default_rng(seed).choice(
            len(cloud), size=draws, p=probs / probs.sum()
        )
        enemies = [cloud[k][1] for k in picks]
        state = player.team.state

        def score(order):
            total = 0.0
            for k, enemy in enumerate(enemies):
                np.random.seed(seed + 1 + k)
                result = Battle(_team(state, order), enemy).battle()
                total += {0: 1.0, 1: -1.0, 2: 0.0}[result]
            return total / len(enemies)

        best = list(range(n))
        best_score = score(best)
        for _ in range(rounds):
            improved = False
            for a in range(n):
                for b in range(a + 1, n):
                    cand = list(best)
                    cand[a], cand[b] = cand[b], cand[a]
                    s = score(cand)
                    if s > best_score + 1e-9:
                        best, best_score, improved = cand, s, True
            if not improved:
                break
    finally:
        np.random.set_state(saved)
    return best


def apply_order(player, order):
    if order == list(range(len(order))):
        return False
    full = order + list(range(len(order), len(player.team)))
    player.reorder(full)
    player.team.move_forward()
    return True


################################################################################
#### Environment
################################################################################


class LobbyEnv(gym.Env):
    """
    Arguments
    ---------
    sampler: SeatSampler choosing the other seats' brains
    min_opponents, max_opponents: the number of other players each game is
        drawn evenly from this range (1 to 7)
    lives: starting lives of every player
    max_turns: games are cut off after this many turns
    max_actions_per_turn: the turn is ended after this many shop actions
    place_bonus: end of game reward is place_bonus * (2 * score - 1)
    search: choose the agent's team order with order_search() each turn
    """

    metadata = {"render_modes": ["ansi"]}

    def __init__(
        self,
        sampler=None,
        min_opponents=1,
        max_opponents=MAX_OPPONENTS,
        lives=None,
        max_turns=MAX_TURNS,
        max_actions_per_turn=30,
        place_bonus=5.0,
        search=False,
    ):
        super().__init__()
        self.sampler = sampler or SeatSampler()
        self.min_opponents = min_opponents
        self.max_opponents = max_opponents
        self.lives = lives
        self.max_turns = max_turns
        self.max_actions_per_turn = max_actions_per_turn
        self.place_bonus = place_bonus
        self.search = search
        self.observation_space = spaces.Box(0.0, 2.0, (LOBBY_OBS_SIZE,), np.float32)
        self.action_space = spaces.Discrete(N_ACTIONS)
        self.engine_errors = 0
        self.reorders = 0
        self.lobby = None

    def set_phase(self, phase):
        self.sampler.phase = phase

    ############################################################################
    #### Gymnasium API
    ############################################################################

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        np.random.seed(int(self.np_random.integers(0, 2**31 - 1)))
        self.rng = random.Random(int(self.np_random.integers(0, 2**31 - 1)))
        options = options or {}
        n_opp = options.get("opponents") or self.rng.randint(
            self.min_opponents, self.max_opponents
        )
        self.lobby = Lobby(n_opp + 1, lives=self.lives)
        self.brains = [None] + (
            options.get("brains") or self.sampler.brains(n_opp, self.rng)
        )
        self.player = self.lobby.players[0]
        self.actions_this_turn = 0
        self._new_turn()
        return self._obs(), self._info()

    def _new_turn(self):
        self.view = self.lobby.view(0)
        self.order = list(range(len(self.view["others"])))
        self.rng.shuffle(self.order)
        self.others = encode_others(self.view, self.order)

    def step(self, action):
        action = int(action)
        if not self.action_masks()[action]:
            raise ValueError(f"Illegal action {action}")
        if action == END_TURN:
            return self._end_turn()
        try:
            apply_action(self.player, action)
        except Exception:
            self.engine_errors += 1
        self.actions_this_turn += 1
        if self.actions_this_turn >= self.max_actions_per_turn:
            return self._end_turn()
        return self._obs(), 0.0, False, False, self._info()

    def action_masks(self):
        return action_mask(self.player)

    ############################################################################
    #### Internals
    ############################################################################

    def _obs(self):
        return encode_lobby(
            self.view, self.others, self.actions_this_turn, self.max_turns
        )

    def _info(self):
        lob = self.lobby
        return {
            "turn": lob.turn,
            "players": lob.n,
            "lives": self.player.lives,
            "wins": lob.wins[0],
            "alive_players": sum(lob.alive),
            "engine_errors": self.engine_errors,
        }

    def _end_turn(self):
        lob = self.lobby
        self.player.team.move_forward()
        try:
            shop_all(lob, self.brains, skip=(0,))
        except Exception:
            self.engine_errors += 1
        if self.search:
            try:
                if apply_order(
                    self.player, order_search(self.player, self.view, seed=lob.turn)
                ):
                    self.reorders += 1
            except Exception:
                self.engine_errors += 1
        try:
            record = lob.battle()
        except Exception:
            self.engine_errors += 1
            info = self._info()
            info.update(result=2, place_score=0.5, game_won=False)
            return self._obs(), 0.0, False, True, info
        mine = next(b for b in record["battles"] if 0 in b["players"])
        side = mine["players"].index(0)
        result = mine["result"] if side == 0 else {0: 1, 1: 0, 2: 2}[mine["result"]]
        reward = {0: 1.0, 1: -1.0, 2: 0.0}[result]

        out = not lob.alive[0]
        won = lob.over and lob.winner == 0
        terminated = out or lob.over
        truncated = (not terminated) and lob.turn >= self.max_turns
        info = self._info()
        info["result"] = result
        if terminated or truncated:
            score = self.place_score()
            reward += self.place_bonus * (2 * score - 1)
            info.update(place_score=score, game_won=won)
        else:
            self.actions_this_turn = 0
            self._new_turn()
        return self._obs(), reward, terminated, truncated, info

    def place_score(self):
        """The agent's place as a score from 0 (last) to 1 (first), known as
        soon as it is out (players still in finish above it)"""
        lob = self.lobby
        if lob.over:
            return lob.score(0)
        if lob.alive[0]:
            ### Cut off: placed by lives among those still in
            better = sum(
                1
                for i in range(1, lob.n)
                if lob.alive[i] and lob.players[i].lives > self.player.lives
            )
            ahead = better
        else:
            ahead = sum(lob.alive)
            ### Players out in the same turn share the agent's place
        place = ahead + 1
        return (lob.n - place) / (lob.n - 1)
