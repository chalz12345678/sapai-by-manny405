import itertools
import random
import unittest

from sapai.lobby import Lobby
from sapai.rl.opponents import GreedyBot


class TestPairings(unittest.TestCase):
    def play_turns(self, lobby, turns):
        """Pair up for several turns without battling (only the schedule)"""
        seen = []
        for _ in range(turns):
            pairs, bye = lobby.pairings()
            for i, j in pairs:
                lobby.met[i][j] = lobby.met[j][i] = lobby.turn
            if bye is not None:
                lobby.last_bye[bye] = lobby.turn
                g = lobby.ghost_for(bye)
                lobby.met[bye][g] = lobby.turn
            seen.append((sorted(tuple(sorted(p)) for p in pairs), bye))
            lobby.turn += 1
        return seen

    def test_even_lobbies_are_a_round_robin(self):
        for n in (2, 4, 6, 8):
            with self.subTest(n=n):
                lobby = Lobby(n)
                turns = self.play_turns(lobby, n - 1)
                met = [p for pairs, _ in turns for p in pairs]
                ### Every pair exactly once in the first n - 1 turns
                self.assertEqual(
                    sorted(met), sorted(itertools.combinations(range(n), 2))
                )
                if n == 2:
                    continue  # one opponent: met every turn
                ### Then the cycle repeats, never the same opponent twice running
                again = self.play_turns(lobby, n - 1)
                for (a, _), (b, _) in zip(turns + again, (turns + again)[1:]):
                    self.assertFalse(set(a) & set(b))

    def test_odd_lobbies_rotate_the_ghost(self):
        for n in (3, 5, 7):
            with self.subTest(n=n):
                lobby = Lobby(n)
                turns = self.play_turns(lobby, n)
                byes = [bye for _, bye in turns]
                ### Everyone has the ghost battle once before anyone twice
                self.assertEqual(sorted(byes), list(range(n)))
                ### Nobody faces the same real opponent two turns running
                for (a, _), (b, _) in zip(turns, turns[1:]):
                    self.assertFalse(set(a) & set(b))

    def test_eliminated_players_are_skipped(self):
        lobby = Lobby(4)
        lobby.alive[2] = False
        pairs, bye = lobby.pairings()
        self.assertNotIn(2, [x for p in pairs for x in p] + [bye])
        self.assertIsNotNone(bye)
        self.assertNotEqual(lobby.ghost_for(bye), 2)


class TestGames(unittest.TestCase):
    def play(self, n, seed):
        lobby = Lobby(n, seed=seed)
        bots = [GreedyBot(random.Random(seed * 10 + i)) for i in range(n)]
        while not lobby.over:
            for i in range(n):
                if lobby.alive[i]:
                    bots[i].shop(lobby.players[i])
            lobby.battle()
            self.assertLess(lobby.turn, 200)
        return lobby

    def test_games_end_with_places(self):
        for n in range(2, 9):
            with self.subTest(n=n):
                lobby = self.play(n, n)
                self.assertLessEqual(sum(lobby.alive), 1)
                self.assertEqual(sorted(lobby.places)[0], 1)
                ### Places follow the turn each player went out
                for i in range(n):
                    for j in range(n):
                        if (
                            lobby.out_turn[i]
                            and lobby.out_turn[j]
                            and lobby.out_turn[i] < lobby.out_turn[j]
                        ):
                            self.assertGreater(lobby.places[i], lobby.places[j])
                for i in range(n):
                    self.assertTrue(0 <= lobby.score(i) <= 1)

    def test_lives_and_wins_add_up(self):
        lobby = self.play(6, 3)
        for rec in lobby.history:
            for b in rec["battles"]:
                self.assertIn(b["result"], (0, 1, 2))
        ### Each player loses at most 1 life a turn and starts with 6
        for i, p in enumerate(lobby.players):
            losses = sum(
                1
                for rec in lobby.history
                for b in rec["battles"]
                if i in b["players"]
                and b["result"] == (1 if b["players"][0] == i else 0)
            )
            self.assertEqual(p.lives, 6 - losses)

    def test_views_show_every_other_player(self):
        lobby = Lobby(5, seed=1)
        bots = [GreedyBot(random.Random(i)) for i in range(5)]
        for i in range(5):
            bots[i].shop(lobby.players[i])
        v = lobby.view(0)
        self.assertEqual(len(v["others"]), 4)
        self.assertTrue(all(o["last_team"] is None for o in v["others"]))
        lobby.battle()
        v = lobby.view(0)
        self.assertTrue(all(o["last_team"] is not None for o in v["others"]))
        self.assertEqual(sum(o["met_last_turn"] for o in v["others"]), 1)
        self.assertEqual(sum(o["since_met"] == 1 for o in v["others"]), 1)

    def test_same_seed_same_game(self):
        a, b = self.play(5, 7), self.play(5, 7)
        self.assertEqual(a.places, b.places)
        self.assertEqual(a.history[-1]["lives"], b.history[-1]["lives"])


if __name__ == "__main__":
    unittest.main()
