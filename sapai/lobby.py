"""
A lobby: 2 to 8 players, each with 6 lives, who meet in battle round robin.

Every turn all players still in the game shop at the same time, then they
are paired up and battle. Pairings are not random: each player meets the
player it has gone longest without meeting (players it has never met
first), so it meets every other player once before meeting anyone again.
Eliminated players are skipped. With an odd number of players left, one of
them (the one that has gone longest without one) has no partner and battles
a ghost: a copy of the team of the player it has gone longest without
meeting. A ghost battle counts only for the player who has no partner.

A loss costs lives (data/turtle_pack.yaml: 1 a loss), a win or a draw costs
nothing, and a player with no lives left is out. The game ends when at most
one player is left. Players are placed by when they went out: the last one
standing is first, and players who went out in the same turn share a place.

After each battle every player knows the team each other player entered
its last battle with (as you would from watching battles), plus their lives,
wins and who it has met when.

    from sapai.lobby import Lobby

    lobby = Lobby(4)
    ... each player shops: lobby.players[i].buy_pet(...) ...
    lobby.battle()           # ends the turn for everyone and battles
    lobby.view(0)            # what player 0 knows
    lobby.over, lobby.places
"""

import numpy as np

from sapai.battle import Battle
from sapai.data import RULES
from sapai.match import lives_lost
from sapai.player import Player
from sapai.teams import Team

MAX_PLAYERS = 8
### "Never met": counts as this many turns ago
NEVER = 10_000


def _matchings(people):
    """Every way to pair up an even-length list (order inside pairs kept)"""
    if not people:
        yield []
        return
    first, rest = people[0], people[1:]
    for k, other in enumerate(rest):
        for m in _matchings(rest[:k] + rest[k + 1 :]):
            yield [(first, other)] + m


class Lobby:
    def __init__(
        self,
        n_players,
        lives=None,
        max_turns=None,
        seed=None,
        lives_lost=lives_lost,
        players=None,
    ):
        """
        n_players: 2 to 8
        lives: starting lives (the rules' 6 by default)
        max_turns: optional turn limit; the game then ends with places by
            lives, then wins
        seed: seeds numpy's random numbers, for a reproducible game
        players: existing Players to use (their lives are reset)
        """
        if not 2 <= n_players <= MAX_PLAYERS:
            raise ValueError(f"a lobby has 2 to {MAX_PLAYERS} players")
        if seed is not None:
            np.random.seed(seed)
        self.n = n_players
        self.start_lives = RULES["starting_lives"] if lives is None else lives
        self.max_turns = max_turns
        self.lives_lost = lives_lost
        if players is None:
            players = [Player(lives=self.start_lives) for _ in range(n_players)]
        if len(players) != n_players:
            raise ValueError("players must have n_players entries")
        self.players = list(players)
        for p in self.players:
            p.lives = self.start_lives
        self.turn = 1
        self.wins = [0] * self.n
        self.alive = [True] * self.n
        self.out_turn = [None] * self.n
        ### Team states as each player entered its last battle
        self.last_teams = [None] * self.n
        ### Who each player battled last turn (None: a ghost) and the result
        ###   from its side (0 won, 1 lost, 2 draw)
        self.last_opponent = [None] * self.n
        self.last_result = [None] * self.n
        ### met[i][j]: last turn i and j battled (a ghost counts for i only)
        self.met = [[None] * self.n for _ in range(self.n)]
        self.last_bye = [None] * self.n
        self.history = []
        self.over = False
        self.places = None

    ############################################################################
    #### Pairings
    ############################################################################

    def since_met(self, i, j):
        t = self.met[i][j]
        return NEVER if t is None else self.turn - t

    def pairings(self):
        """
        This turn's battles: (pairs, bye). pairs is a list of (i, j); bye is
        the player without a partner, or None. The pairing that best keeps
        to round robin is chosen: the most turns since each pair last met
        (never met first), and for the bye, the player who has gone longest
        without one. Ties go to the lowest seats.
        """
        people = [i for i in range(self.n) if self.alive[i]]
        bye_options = [None]
        if len(people) % 2:
            ### Longest without a bye first, then lowest seat
            bye_options = sorted(
                people,
                key=lambda i: (
                    -(
                        NEVER
                        if self.last_bye[i] is None
                        else self.turn - self.last_bye[i]
                    ),
                    i,
                ),
            )[:1]
        best, best_score = None, None
        for bye in bye_options:
            rest = [i for i in people if i != bye]
            for m in _matchings(rest):
                ### Sum of how long each pair has gone without meeting, with
                ###   the smallest one counted most (no early rematch)
                gaps = sorted(self.since_met(i, j) for i, j in m)
                score = (gaps[0] if gaps else 0, sum(gaps))
                if best_score is None or score > best_score:
                    best, best_score = (m, bye), score
        return best

    def ghost_for(self, i):
        """The player whose team player i battles as a ghost"""
        others = [j for j in range(self.n) if j != i and self.alive[j]]
        return max(others, key=lambda j: (self.since_met(i, j), -j))

    ############################################################################
    #### What each player can see
    ############################################################################

    def last_team(self, j):
        state = self.last_teams[j]
        return None if state is None else Team.from_state(state)

    def view(self, i):
        """Everything player i knows: its own state and every other player's"""
        others = []
        for j in range(self.n):
            if j == i:
                continue
            others.append(
                {
                    "seat": j,
                    "last_team": self.last_team(j),
                    "lives": self.players[j].lives,
                    "wins": self.wins[j],
                    "alive": self.alive[j],
                    "since_met": None
                    if self.met[i][j] is None
                    else self.turn - self.met[i][j],
                    "met_last_turn": self.last_opponent[i] == j,
                }
            )
        return {
            "player": self.players[i],
            "turn": self.turn,
            "lives": self.players[i].lives,
            "wins": self.wins[i],
            "last_result": self.last_result[i],
            "alive": self.alive[i],
            "players": self.n,
            "alive_players": sum(self.alive),
            "others": others,
        }

    ############################################################################
    #### Playing
    ############################################################################

    def _result(self, i, j, result):
        """Apply a battle result between i (side 0) and j (side 1); j None
        for a ghost"""
        if result == 0:
            self.wins[i] += 1
            if j is not None:
                self.players[j].lives -= self.lives_lost(self.turn)
        elif result == 1:
            self.players[i].lives -= self.lives_lost(self.turn)
            if j is not None:
                self.wins[j] += 1
        self.last_result[i] = result
        if j is not None:
            self.last_result[j] = {0: 1, 1: 0, 2: 2}[result]

    def battle(self):
        """
        End the turn for every player still in, battle the pairings, apply
        lives and wins, and start the next turn (unless the game is over).
        Returns a record of the turn.
        """
        if self.over:
            raise Exception("The game is over")
        people = [i for i in range(self.n) if self.alive[i]]
        for i in people:
            self.players[i].end_turn()
            self.players[i].team.move_forward()
            self.last_teams[i] = self.players[i].team.state
        pairs, bye = self.pairings()
        battles = []
        for i, j in pairs:
            result = Battle(self.players[i].team, self.players[j].team).battle()
            self._result(i, j, result)
            self.met[i][j] = self.met[j][i] = self.turn
            self.last_opponent[i], self.last_opponent[j] = j, i
            battles.append({"players": [i, j], "result": result})
        if bye is not None:
            ghost = self.ghost_for(bye)
            result = Battle(
                self.players[bye].team, Team.from_state(self.last_teams[ghost])
            ).battle()
            self._result(bye, None, result)
            self.met[bye][ghost] = self.turn
            self.last_bye[bye] = self.turn
            self.last_opponent[bye] = ghost
            battles.append(
                {"players": [bye, None], "ghost_of": ghost, "result": result}
            )

        for i in people:
            if self.players[i].lives <= 0:
                self.alive[i] = False
                self.out_turn[i] = self.turn
        record = {
            "turn": self.turn,
            "battles": battles,
            "lives": [p.lives for p in self.players],
            "wins": list(self.wins),
            "alive": list(self.alive),
        }
        self.history.append(record)

        left = sum(self.alive)
        if left <= 1 or (self.max_turns is not None and self.turn >= self.max_turns):
            self._finish()
            return record
        self.turn += 1
        for i in range(self.n):
            if self.alive[i]:
                self.players[i].start_turn(winner=(self.last_result[i] != 1))
        return record

    def _finish(self):
        """Places: still in first (by lives, then wins), then by turn out"""

        def key(i):
            if self.alive[i]:
                return (1, NEVER, self.players[i].lives, self.wins[i])
            return (0, self.out_turn[i], 0, 0)

        order = sorted(range(self.n), key=key, reverse=True)
        self.places = [None] * self.n
        place = 1
        for k, i in enumerate(order):
            if k and key(i) != key(order[k - 1]):
                place = k + 1
            self.places[i] = place
        self.over = True

    @property
    def winner(self):
        """The player in first place alone, or None (no game yet, or a tie)"""
        if not self.over:
            return None
        first = [i for i in range(self.n) if self.places[i] == 1]
        return first[0] if len(first) == 1 else None

    def score(self, i):
        """Player i's place as a score from 0 (last) to 1 (first)"""
        if not self.over:
            return None
        return (self.n - self.places[i]) / (self.n - 1)
