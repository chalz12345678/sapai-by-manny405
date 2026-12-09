# Lobby models

Trained from scratch by `sapai.rl.lobby_train` in lobbies of 2 to 8
players (1 to 7 opponents, round robin, 6 lives each), seeing every
other player's last team. First against random and greedy bots until
they place well enough (graduated), then in self-play against their own
earlier versions with a few greedy and random players mixed in. Each
generation is a model that placed at least 0.70 (1 is first, 0 last) in
lobbies made only of the generation before, in two tests running.

`NAME.zip` is the newest milestone of each model (older ones are in
git history); load with `MaskablePPO.load`. `lobby_token_search` uses the
end of turn team order search (`sapai.rl.lobby_env.order_search`) when
it plays.

| Model | Milestone | Steps | Hours | vs greedy lobbies | vs previous generation | When |
|---|---|---|---|---|---|---|
| lobby_token | graduated | 7,600,000 | 18.9 | 0.90 (73% won) | - | 2026-11-28 17:23 UTC |
| lobby_token | generation1 | 11,200,000 | 41.5 | 0.92 (81% won) | 0.73 (52% won) | 2026-11-29 19:36 UTC |
| lobby_token | generation2 | 15,000,000 | 62.4 | 0.96 (89% won) | 0.78 (60% won) | 2026-11-30 16:27 UTC |
| lobby_token | generation3 | 20,200,000 | 87.6 | 0.94 (94% won) | 0.73 (61% won) | 2026-12-01 18:31 UTC |
| lobby_token | generation4 | 36,000,000 | 156.8 | 0.97 (96% won) | 0.75 (59% won) | 2026-12-04 17:21 UTC |
| lobby_token | generation5 | 64,600,000 | 255.4 | 0.99 (99% won) | 0.73 (52% won) | 2026-12-09 10:06 UTC |
| lobby_token_search | graduated | 3,600,000 | 26.5 | 0.82 (60% won) | - | 2026-11-29 02:42 UTC |
| lobby_token_search | generation1 | 4,800,000 | 37.5 | 0.95 (86% won) | 0.87 (77% won) | 2026-11-30 01:32 UTC |
| lobby_token_search | generation2 | 5,600,000 | 53.3 | 0.96 (90% won) | 0.76 (51% won) | 2026-11-30 17:23 UTC |
| lobby_token_search | generation3 | 8,600,000 | 101.1 | 0.99 (96% won) | 0.74 (49% won) | 2026-12-02 22:34 UTC |
| lobby_token_search | generation4 | 13,400,000 | 169.4 | 0.99 (98% won) | 0.70 (51% won) | 2026-12-05 23:33 UTC |
| lobby_token_search | generation5 | 16,400,000 | 205.3 | 1.00 (99% won) | 0.71 (52% won) | 2026-12-08 02:00 UTC |

Place score: the agent's place from 0 (last) to 1 (first), averaged over test games with 1 to 7 opponents.
