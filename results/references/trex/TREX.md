# T-Rex closed loop: CPU baselines

Issue #33, W2 quality suite. This page reports what the closed loop measures today, which is the harness
and four model-free baselines. It reports no result for any model.

## What is and is not measured

**Measured.**
- The Chrome dino game (a deterministic Python clone) played for 60 s on each of
  5 seeded courses (seeds 0 to 4), with the original
  game's obstacle rules (`original` course), by four deciders that need no model:
  the planner's own recommendation read from the request text (`planner-oracle`), `always-run`, a seeded
  `uniform-random` pick, and the `planner-oracle` reached through our `/v1/systemone` client against an
  in-process test instance of our server (`wire(planner-oracle)`), which proves the wire path end to end.
- Each decider with the shield on and off. "Survived" means zero deaths in the 60 s.
- Per seed: deaths, score, decisions, agreement with the planner's best move, shield interventions, errors.

**Not measured.**
- **No model.** No System One model, hosted or ours, was run. Nothing here says how well any model plays.
- **Lockstep, not real time.** The game is frozen while the decider answers and plays
  6 frames per decision. Answer latency is therefore not part of play. The
  recorded per-decision latency is wall time of the decider call on this host and plays no part in the game.
  The decider times below are for an in-process stub and, for the wire row, an in-process test client; they
  say nothing about a real server or network.
- **Not comparable to CLM's published 5/5.** CLM's README reports 5 of 5 seeds survived in real time, with
  six requests in flight and the shield on. That is a different mode (real time, answer latency, discarded
  late answers, a GPU-served model). Our table is lockstep and model-free, so its survival numbers
  must not be set beside CLM's as a like-for-like result. The two share the engine, the planner and the
  request format; the course seeds are the same (0 to 4), and a full minute without a death
  scores 697 on every seed (the score is distance, which does not depend on the obstacles), and CLM's
  published runs show the same 697, which is a check on the engine and says nothing about the deciders.
- **The shield does much of the work.** With the shield on, the planner's labels veto an unsafe answer and two
  further bounded physics checks (arrival and emergency) can change the keys, so survival with the shield on
  measures the decider and the shield together. `always-run` never acts, yet with the shield on it survives 5 of 5 courses (233 interventions), and with the shield off it survives 0 of 5 (60 deaths). Survival with the shield on therefore cannot
  tell a good decider from a bad one on these courses; the shield-off rows, where the decider's own answer
  stands, and the agreement column are the signal.

## Results

Lockstep, 6 frames per decision, shield as labelled.

| Decider | Shield | Survived (of 5) | Deaths | Mean best score | Decisions / seed | Agreement with planner | Vetoes | Arrival saves | Emergency saves | Errors | Decide p50 (ms) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| planner-oracle | on | 5 / 5 | 0 | 697.0 | 600.0 | 1.0 | 0 | 57 | 4 | 0 | 0.002 |
| planner-oracle | off | 5 / 5 | 0 | 697.0 | 600.0 | 1.0 | 0 | 0 | 0 | 0 | 0.002 |
| always-run | on | 5 / 5 | 0 | 697.0 | 600.0 | 0.737 | 0 | 46 | 187 | 0 | 0.001 |
| always-run | off | 0 / 5 | 60 | 46.0 | 605.0 | 0.922 | 0 | 0 | 0 | 0 | 0.001 |
| uniform-random | on | 0 / 5 | 12 | 399.8 | 601.0 | 0.473 | 190 | 470 | 100 | 0 | 0.002 |
| uniform-random | off | 0 / 5 | 58 | 59.2 | 604.6 | 0.466 | 0 | 0 | 0 | 0 | 0.001 |
| wire(planner-oracle) | on | 5 / 5 | 0 | 697.0 | 600.0 | 1.0 | 0 | 57 | 4 | 0 | 1.065 |
| wire(planner-oracle) | off | 5 / 5 | 0 | 697.0 | 600.0 | 1.0 | 0 | 0 | 0 | 0 | 1.069 |

Columns. *Vetoes*: the decider's most probable answer was labelled unsafe, so the shield replaced it with its
most probable safe one. *Arrival saves*: the arrival check changed the chosen action. *Emergency saves*: the
emergency check changed the held keys between decisions. Interventions are zero with the shield off, because
neither check runs. *Agreement*: share of decisions whose proposal has the same effect as the planner's best
move (jump and run are the same in the air). *Decide p50*: median over seeds of each seed's median decider
call time on this host.

The wire path: on every seed, with the shield on and off, the `wire(planner-oracle)` trajectory is
identical to the direct `planner-oracle` one (the per-seed fingerprint below covers every decision and
the end state), so the client, the server and the wire format change nothing about play.

The shield also acts on the planner-oracle itself: its arrival and emergency checks changed the keys
61 times
over 5 courses although the oracle always plays the planner's best
move, so the shield is not a no-op on a perfect decider.

<details><summary>Every seed</summary>

| Decider | Shield | Seed | Survived | Deaths | Best score | Decisions | Agreement | Vetoes | Arrival | Emergency | Errors | Trajectory (sha256, first 12) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| planner-oracle | on | 0 | yes | 0 | 697 | 600 | 1.0 | 0 | 9 | 1 | 0 | `c2093e075232` |
| planner-oracle | on | 1 | yes | 0 | 697 | 600 | 1.0 | 0 | 15 | 1 | 0 | `8814fb54d671` |
| planner-oracle | on | 2 | yes | 0 | 697 | 600 | 1.0 | 0 | 15 | 0 | 0 | `48270c4c2c3d` |
| planner-oracle | on | 3 | yes | 0 | 697 | 600 | 1.0 | 0 | 9 | 1 | 0 | `995dcac31ba7` |
| planner-oracle | on | 4 | yes | 0 | 697 | 600 | 1.0 | 0 | 9 | 1 | 0 | `bef84a0e9974` |
| planner-oracle | off | 0 | yes | 0 | 697 | 600 | 1.0 | 0 | 0 | 0 | 0 | `8c3247501880` |
| planner-oracle | off | 1 | yes | 0 | 697 | 600 | 1.0 | 0 | 0 | 0 | 0 | `00088e190b90` |
| planner-oracle | off | 2 | yes | 0 | 697 | 600 | 1.0 | 0 | 0 | 0 | 0 | `9cadd87d4896` |
| planner-oracle | off | 3 | yes | 0 | 697 | 600 | 1.0 | 0 | 0 | 0 | 0 | `22ed58a134cd` |
| planner-oracle | off | 4 | yes | 0 | 697 | 600 | 1.0 | 0 | 0 | 0 | 0 | `36b3619cb16d` |
| always-run | on | 0 | yes | 0 | 697 | 600 | 0.75 | 0 | 10 | 34 | 0 | `3133a80fdf3a` |
| always-run | on | 1 | yes | 0 | 697 | 600 | 0.727 | 0 | 6 | 42 | 0 | `ed8304bcd80d` |
| always-run | on | 2 | yes | 0 | 697 | 600 | 0.732 | 0 | 12 | 35 | 0 | `6bddd4901ddc` |
| always-run | on | 3 | yes | 0 | 697 | 600 | 0.733 | 0 | 10 | 37 | 0 | `9a5e58ac8633` |
| always-run | on | 4 | yes | 0 | 697 | 600 | 0.742 | 0 | 8 | 39 | 0 | `24ef32274616` |
| always-run | off | 0 | no | 12 | 46 | 605 | 0.922 | 0 | 0 | 0 | 0 | `20414ebe9fbf` |
| always-run | off | 1 | no | 12 | 46 | 605 | 0.921 | 0 | 0 | 0 | 0 | `20414ebe9fbf` |
| always-run | off | 2 | no | 12 | 46 | 605 | 0.921 | 0 | 0 | 0 | 0 | `20414ebe9fbf` |
| always-run | off | 3 | no | 12 | 46 | 605 | 0.922 | 0 | 0 | 0 | 0 | `20414ebe9fbf` |
| always-run | off | 4 | no | 12 | 46 | 605 | 0.922 | 0 | 0 | 0 | 0 | `20414ebe9fbf` |
| uniform-random | on | 0 | no | 2 | 405 | 601 | 0.491 | 31 | 84 | 26 | 0 | `90fae2f74bfb` |
| uniform-random | on | 1 | no | 1 | 536 | 600 | 0.483 | 43 | 88 | 20 | 0 | `49d4e06e4310` |
| uniform-random | on | 2 | no | 6 | 159 | 603 | 0.468 | 33 | 93 | 13 | 0 | `62ce912ec8fc` |
| uniform-random | on | 3 | no | 1 | 496 | 600 | 0.447 | 42 | 110 | 22 | 0 | `4ba1ed8e0413` |
| uniform-random | on | 4 | no | 2 | 403 | 601 | 0.474 | 41 | 95 | 19 | 0 | `72c2123a2e2c` |
| uniform-random | off | 0 | no | 11 | 64 | 605 | 0.469 | 0 | 0 | 0 | 0 | `cb71690838f0` |
| uniform-random | off | 1 | no | 12 | 56 | 603 | 0.486 | 0 | 0 | 0 | 0 | `042c3e7936c7` |
| uniform-random | off | 2 | no | 12 | 54 | 605 | 0.445 | 0 | 0 | 0 | 0 | `6814f35c332a` |
| uniform-random | off | 3 | no | 12 | 60 | 605 | 0.473 | 0 | 0 | 0 | 0 | `33194b9b4e77` |
| uniform-random | off | 4 | no | 11 | 62 | 605 | 0.458 | 0 | 0 | 0 | 0 | `c0574ce232b6` |
| wire(planner-oracle) | on | 0 | yes | 0 | 697 | 600 | 1.0 | 0 | 9 | 1 | 0 | `c2093e075232` |
| wire(planner-oracle) | on | 1 | yes | 0 | 697 | 600 | 1.0 | 0 | 15 | 1 | 0 | `8814fb54d671` |
| wire(planner-oracle) | on | 2 | yes | 0 | 697 | 600 | 1.0 | 0 | 15 | 0 | 0 | `48270c4c2c3d` |
| wire(planner-oracle) | on | 3 | yes | 0 | 697 | 600 | 1.0 | 0 | 9 | 1 | 0 | `995dcac31ba7` |
| wire(planner-oracle) | on | 4 | yes | 0 | 697 | 600 | 1.0 | 0 | 9 | 1 | 0 | `bef84a0e9974` |
| wire(planner-oracle) | off | 0 | yes | 0 | 697 | 600 | 1.0 | 0 | 0 | 0 | 0 | `8c3247501880` |
| wire(planner-oracle) | off | 1 | yes | 0 | 697 | 600 | 1.0 | 0 | 0 | 0 | 0 | `00088e190b90` |
| wire(planner-oracle) | off | 2 | yes | 0 | 697 | 600 | 1.0 | 0 | 0 | 0 | 0 | `9cadd87d4896` |
| wire(planner-oracle) | off | 3 | yes | 0 | 697 | 600 | 1.0 | 0 | 0 | 0 | 0 | `22ed58a134cd` |
| wire(planner-oracle) | off | 4 | yes | 0 | 697 | 600 | 1.0 | 0 | 0 | 0 | 0 | `36b3619cb16d` |

</details>

## Reproduce

```
uv sync --extra dev --extra serve
uv run python scripts/run_trex.py
```

It takes under a minute on a laptop CPU and writes `results.json` and this page. Every field except the
`timing` blocks is reproducible bit for bit (the `trajectory_sha256` fingerprints every decision). The
settings: lockstep 6 frames per decision, 60 FPS, `original`
course, seeds 0 to 4.

## Provenance

The engine, planner, safety shield and course are ported from the T-Rex example of
[https://github.com/Contrastive-LM/CLM](https://github.com/Contrastive-LM/CLM) at `458fa3dcace4ea8b065289d03d4df12452ddd7aa` (Apache-2.0), which took them from
[laya-vs-jev](https://github.com/virajbhartiya/laya-vs-jev) (Apache-2.0); the game rules follow Chromium
(BSD-3-Clause). See `src/systemone/bench/trex/NOTICE`. The decision loop and prompt are our own. Against the
upstream player in its lockstep mode, run with the same stub deciders, this loop gives the same deaths,
scores, decision counts, agreement and shield counts on every seed, with the shield on and off, on both
course styles (`scripts/trex_parity_check.py`).
