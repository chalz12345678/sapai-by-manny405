import random
import unittest

import numpy as np

from sapai.lobby import Lobby
from sapai.rl import lobby_env as L
from sapai.rl.opponents import GreedyBot
from sapai.scenarios import make_team


def random_play(env, games, seed=0):
    rng = np.random.default_rng(seed)
    infos = []
    obs, _ = env.reset(seed=seed)
    while len(infos) < games:
        legal = np.flatnonzero(env.action_masks())
        a = L.END_TURN if rng.random() < 0.2 else int(rng.choice(legal))
        obs, r, term, trunc, info = env.step(a)
        assert obs.shape == (L.LOBBY_OBS_SIZE,)
        if term or trunc:
            infos.append(info)
            obs, _ = env.reset()
    return infos


class TestLobbyEnv(unittest.TestCase):
    def test_games_end_with_a_place(self):
        env = L.LobbyEnv()
        for info in random_play(env, 12):
            self.assertTrue(0 <= info["place_score"] <= 1)
            self.assertTrue(2 <= info["players"] <= 8)
        self.assertEqual(env.engine_errors, 0)

    def test_observation_shows_every_opponent(self):
        env = L.LobbyEnv()
        obs, _ = env.reset(seed=3, options={"opponents": 5})
        others = obs[L.BASE_OBS_SIZE :]
        blocks = others[: L.MAX_OPPONENTS * L.OPP_BLOCK].reshape(
            L.MAX_OPPONENTS, L.OPP_BLOCK
        )
        g = blocks[:, -L.OPP_GLOBAL :]
        self.assertEqual(g[:, 0].sum(), 5)  # five seats taken
        self.assertEqual(g[:, 4].sum(), 0)  # no team seen before the first battle
        self.assertEqual(g[:, 6].sum(), 5)  # never met anyone yet
        obs, *_ = env.step(L.END_TURN)
        blocks = obs[L.BASE_OBS_SIZE :][: L.MAX_OPPONENTS * L.OPP_BLOCK].reshape(
            L.MAX_OPPONENTS, L.OPP_BLOCK
        )
        g = blocks[:, -L.OPP_GLOBAL :]
        self.assertEqual(g[:, 4].sum(), 5)  # every last team is seen
        self.assertEqual(g[:, 5].sum(), 1)  # one of them was the opponent

    def test_rewards_add_up(self):
        env = L.LobbyEnv(place_bonus=5.0)
        rng = np.random.default_rng(1)
        env.reset(seed=1)
        total, battles = 0.0, []
        while True:
            obs, r, term, trunc, info = env.step(L.END_TURN)
            total += r
            if "result" in info:
                battles.append({0: 1, 1: -1, 2: 0}[info["result"]])
            if term or trunc:
                break
        self.assertAlmostEqual(
            total, sum(battles) + 5.0 * (2 * info["place_score"] - 1)
        )


class TestSearch(unittest.TestCase):
    def test_finds_a_better_order(self):
        """Pig 1/9 in front draws against Pig 9/9 (both pigs trade down);
        Pig 9/1 in front kills it first and Pig 1/9 is left: a win"""
        lobby = Lobby(2, seed=0)
        me, them = lobby.players
        me.team = make_team(["Pig 1/9", "Pig 9/1"])
        them.team = make_team(["Pig 9/9"])
        lobby.last_teams[1] = them.team.state
        view = lobby.view(0)
        order = L.order_search(me, view)
        self.assertEqual(order, [1, 0])
        L.apply_order(me, order)
        self.assertEqual([s.pet.attack for s in me.team if not s.empty], [9, 1])

    def test_keeps_order_without_information(self):
        lobby = Lobby(3, seed=0)
        me = lobby.players[0]
        me.team = make_team(["Ant 1/1", "Pig 10/10"])
        self.assertEqual(L.order_search(me, lobby.view(0)), [0, 1])

    def test_search_leaves_the_random_state_alone(self):
        lobby = Lobby(2, seed=0)
        me, them = lobby.players
        me.team = make_team(["Ant 1/1", "Pig 10/10", "Fish 2/2"])
        lobby.last_teams[1] = make_team(["Fish 5/5"]).state
        np.random.seed(5)
        before = np.random.random()
        np.random.seed(5)
        L.order_search(me, lobby.view(0))
        self.assertEqual(np.random.random(), before)

    def test_search_env_plays(self):
        env = L.LobbyEnv(search=True)
        random_play(env, 4, seed=2)
        self.assertEqual(env.engine_errors, 0)


class TestSeats(unittest.TestCase):
    def test_bots_phase_uses_bots(self):
        s = L.SeatSampler(phase="bots")
        brains = s.brains(50, random.Random(0))
        names = {b.name for b in brains}
        self.assertEqual(names, {"greedy", "random"})

    def test_selfplay_without_models_falls_back_to_bots(self):
        s = L.SeatSampler(pool_dir="/nonexistent", phase="selfplay")
        self.assertTrue(
            all(b.name in ("greedy", "random") for b in s.brains(10, random.Random(0)))
        )


if __name__ == "__main__":
    unittest.main()
