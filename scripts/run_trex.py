"""Run the T-Rex closed loop for the CPU baselines and write results/references/trex/.

    uv run python scripts/run_trex.py            # 5 seeds x 60 s x 4 deciders x shield on/off, CPU only

The game is played in deterministic lockstep (frozen while the decider answers), so every non-timing field
is reproducible. Deciders: planner-oracle, always-run, uniform-random (seeded), and the planner-oracle
reached through our ``/v1/systemone`` client against an in-process test server. No model, GPU or network
call is made. Needs the ``serve`` extra (fastapi, httpx).

Outputs, in ``results/references/trex/``: ``results.json`` (every seed's report) and ``TREX.md``.
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from systemone.bench.trex import (
    AlwaysRunDecider,
    Decider,
    DeciderModel,
    PlannerOracleDecider,
    SeedReport,
    UniformRandomDecider,
    WireDecider,
    play,
)
from systemone.bench.trex.loop import COURSE_STYLES
from systemone.serve.client import SystemOneClient

ROOT = Path(__file__).resolve().parent.parent / "results" / "references" / "trex"
UPSTREAM = "https://github.com/Contrastive-LM/CLM"
UPSTREAM_COMMIT = "458fa3dcace4ea8b065289d03d4df12452ddd7aa"
WIRE_MODEL = "trex-planner-oracle"

DeciderFactory = Callable[[int], Decider]


def wire_decider_factory() -> DeciderFactory:
    """The planner-oracle behind an in-process ``/v1/systemone`` test server, reached by our client."""
    from fastapi.testclient import TestClient

    from systemone.serve.app import create_app

    app = create_app(DeciderModel(PlannerOracleDecider(), model_id=WIRE_MODEL), name=WIRE_MODEL)
    http = TestClient(app)
    client = SystemOneClient("http://testserver", model=WIRE_MODEL, http=http, workers=1)
    return lambda seed: WireDecider(client, name="wire(planner-oracle)")


def deciders() -> dict[str, DeciderFactory]:
    return {
        "planner-oracle": lambda seed: PlannerOracleDecider(),
        "always-run": lambda seed: AlwaysRunDecider(),
        "uniform-random": lambda seed: UniformRandomDecider(seed),
        "wire(planner-oracle)": wire_decider_factory(),
    }


def summarise(reports: list[SeedReport]) -> dict[str, Any]:
    def total(field: str) -> int:
        return sum(getattr(r, field) for r in reports)

    p50 = [r.timing["decide_ms_p50"] for r in reports if r.timing["decide_ms_p50"] is not None]
    return {
        "seeds": len(reports),
        "survived": sum(r.survived for r in reports),
        "deaths": total("deaths"),
        "mean_best_score": round(statistics.fmean(r.best_score for r in reports), 1),
        "mean_decisions": round(statistics.fmean(r.decisions for r in reports), 1),
        "mean_agreement_with_planner": round(
            statistics.fmean(r.agreement_with_planner or 0 for r in reports), 3
        ),
        "vetoes": total("vetoes"),
        "arrival_saves": total("arrival_saves"),
        "emergency_saves": total("emergency_saves"),
        "shield_interventions": total("shield_interventions"),
        "errors": total("errors"),
        "decide_ms_p50_median": round(statistics.median(p50), 3) if p50 else None,
    }


def table(runs: list[dict[str, Any]]) -> str:
    head = (
        "| Decider | Shield | Survived (of 5) | Deaths | Mean best score | Decisions / seed | Agreement with planner "
        "| Vetoes | Arrival saves | Emergency saves | Errors | Decide p50 (ms) |\n"
        "|---|---|---|---|---|---|---|---|---|---|---|---|\n"
    )
    rows = []
    for run in runs:
        s = run["summary"]
        rows.append(
            f"| {run['decider']} | {'on' if run['shield'] else 'off'} | {s['survived']} / {s['seeds']} "
            f"| {s['deaths']} | {s['mean_best_score']} | {s['mean_decisions']} | {s['mean_agreement_with_planner']} "
            f"| {s['vetoes']} | {s['arrival_saves']} | {s['emergency_saves']} | {s['errors']} "
            f"| {s['decide_ms_p50_median']} |"
        )
    return head + "\n".join(rows) + "\n"


def per_seed_table(runs: list[dict[str, Any]]) -> str:
    head = (
        "| Decider | Shield | Seed | Survived | Deaths | Best score | Decisions | Agreement | Vetoes | Arrival | "
        "Emergency | Errors | Trajectory (sha256, first 12) |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|\n"
    )
    rows = []
    for run in runs:
        for r in run["reports"]:
            rows.append(
                f"| {r['decider']} | {'on' if r['shield'] else 'off'} | {r['seed']} | "
                f"{'yes' if r['survived'] else 'no'} | {r['deaths']} | {r['best_score']} | {r['decisions']} | "
                f"{r['agreement_with_planner']} | {r['vetoes']} | {r['arrival_saves']} | "
                f"{r['emergency_saves']} | {r['errors']} | `{r['trajectory_sha256'][:12]}` |"
            )
    return head + "\n".join(rows) + "\n"


def markdown(meta: dict[str, Any], runs: list[dict[str, Any]], wire_matches: dict[str, bool]) -> str:
    def find(decider: str, shield: bool) -> dict[str, Any]:
        return next(r["summary"] for r in runs if r["decider"] == decider and r["shield"] == shield)

    shield_on, shield_off = find("always-run", True), find("always-run", False)
    shield_line = (
        f"`always-run` never acts, yet with the shield on it survives {shield_on['survived']} of "
        f"{shield_on['seeds']} courses ({shield_on['shield_interventions']} interventions), and with the shield "
        f"off it survives {shield_off['survived']} of {shield_off['seeds']} ({shield_off['deaths']} deaths)."
    )
    wire_line = (
        "identical"
        if all(wire_matches.values())
        else "NOT identical (" + ", ".join(k for k, v in wire_matches.items() if not v) + ")"
    )
    return f"""# T-Rex closed loop: CPU baselines

Issue #33, W2 quality suite. This page reports what the closed loop measures today, which is the harness
and four model-free baselines. It reports no result for any model.

## What is and is not measured

**Measured.**
- The Chrome dino game (a deterministic Python clone) played for {meta["duration_s"]:.0f} s on each of
  {meta["seeds"]} seeded courses (seeds {meta["seed_list"][0]} to {meta["seed_list"][-1]}), with the original
  game's obstacle rules (`{meta["course_style"]}` course), by four deciders that need no model:
  the planner's own recommendation read from the request text (`planner-oracle`), `always-run`, a seeded
  `uniform-random` pick, and the `planner-oracle` reached through our `/v1/systemone` client against an
  in-process test instance of our server (`wire(planner-oracle)`), which proves the wire path end to end.
- Each decider with the shield on and off. "Survived" means zero deaths in the {meta["duration_s"]:.0f} s.
- Per seed: deaths, score, decisions, agreement with the planner's best move, shield interventions, errors.

**Not measured.**
- **No model.** No System One model, hosted or ours, was run. Nothing here says how well any model plays.
- **Lockstep, not real time.** The game is frozen while the decider answers and plays
  {meta["frames_per_decision"]} frames per decision. Answer latency is therefore not part of play. The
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
  measures the decider and the shield together. {shield_line} Survival with the shield on therefore cannot
  tell a good decider from a bad one on these courses; the shield-off rows, where the decider's own answer
  stands, and the agreement column are the signal.

## Results

Lockstep, {meta["frames_per_decision"]} frames per decision, shield as labelled.

{table(runs)}
Columns. *Vetoes*: the decider's most probable answer was labelled unsafe, so the shield replaced it with its
most probable safe one. *Arrival saves*: the arrival check changed the chosen action. *Emergency saves*: the
emergency check changed the held keys between decisions. Interventions are zero with the shield off, because
neither check runs. *Agreement*: share of decisions whose proposal has the same effect as the planner's best
move (jump and run are the same in the air). *Decide p50*: median over seeds of each seed's median decider
call time on this host.

The wire path: on every seed, with the shield on and off, the `wire(planner-oracle)` trajectory is
{wire_line} to the direct `planner-oracle` one (the per-seed fingerprint below covers every decision and
the end state), so the client, the server and the wire format change nothing about play.

The shield also acts on the planner-oracle itself: its arrival and emergency checks changed the keys
{find("planner-oracle", True)["arrival_saves"] + find("planner-oracle", True)["emergency_saves"]} times
over {find("planner-oracle", True)["seeds"]} courses although the oracle always plays the planner's best
move, so the shield is not a no-op on a perfect decider.

<details><summary>Every seed</summary>

{per_seed_table(runs)}
</details>

## Reproduce

```
uv sync --extra dev --extra serve
uv run python scripts/run_trex.py
```

It takes under a minute on a laptop CPU and writes `results.json` and this page. Every field except the
`timing` blocks is reproducible bit for bit (the `trajectory_sha256` fingerprints every decision). The
settings: lockstep {meta["frames_per_decision"]} frames per decision, 60 FPS, `{meta["course_style"]}`
course, seeds {meta["seed_list"][0]} to {meta["seed_list"][-1]}.

## Provenance

The engine, planner, safety shield and course are ported from the T-Rex example of
[{UPSTREAM}]({UPSTREAM}) at `{UPSTREAM_COMMIT}` (Apache-2.0), which took them from
[laya-vs-jev](https://github.com/virajbhartiya/laya-vs-jev) (Apache-2.0); the game rules follow Chromium
(BSD-3-Clause). See `src/systemone/bench/trex/NOTICE`. The decision loop and prompt are our own. Against the
upstream player in its lockstep mode, run with the same stub deciders, this loop gives the same deaths,
scores, decision counts, agreement and shield counts on every seed, with the shield on and off, on both
course styles (`scripts/trex_parity_check.py`).
"""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, default=5, help="courses; course i uses --seed + i")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--duration", type=float, default=60.0, help="seconds of live play per course")
    ap.add_argument("--frames-per-decision", type=int, default=6)
    ap.add_argument("--course-style", choices=COURSE_STYLES, default="original")
    ap.add_argument("--out", type=Path, default=ROOT)
    args = ap.parse_args()

    seed_list = [args.seed + i for i in range(args.seeds)]
    factories = deciders()
    runs: list[dict[str, Any]] = []
    started = time.time()
    for name, make in factories.items():
        for shield in (True, False):
            reports = [
                play(
                    seed,
                    make(seed),
                    shield=shield,
                    duration_s=args.duration,
                    frames_per_decision=args.frames_per_decision,
                    course_style=args.course_style,
                )
                for seed in seed_list
            ]
            run = {
                "decider": name,
                "shield": shield,
                "summary": summarise(reports),
                "reports": [r.to_dict() for r in reports],
            }
            runs.append(run)
            s = run["summary"]
            print(
                f"{name:<22} shield={'on ' if shield else 'off'} survived {s['survived']}/{s['seeds']} "
                f"deaths={s['deaths']} score={s['mean_best_score']} agree={s['mean_agreement_with_planner']} "
                f"saves={s['shield_interventions']}",
                flush=True,
            )

    def fingerprints(decider: str, shield: bool) -> list[str]:
        run = next(r for r in runs if r["decider"] == decider and r["shield"] == shield)
        return [r["trajectory_sha256"] for r in run["reports"]]

    wire_matches = {
        "on" if shield else "off": fingerprints("wire(planner-oracle)", shield)
        == fingerprints("planner-oracle", shield)
        for shield in (True, False)
    }
    meta = {
        "what": "T-Rex closed loop, CPU baselines, deterministic lockstep (issue #33, W2 quality suite)",
        "mode": "lockstep",
        "frames_per_decision": args.frames_per_decision,
        "duration_s": args.duration,
        "seeds": args.seeds,
        "seed_list": seed_list,
        "course_style": args.course_style,
        "survived_means": f"zero deaths in {args.duration:.0f} s of live play",
        "request": "state / question 'Choose the best safe action for the dinosaur.' / jump, duck, run",
        "upstream": {"repo": UPSTREAM, "commit": UPSTREAM_COMMIT, "license": "Apache-2.0"},
        "wire_matches_direct_oracle": wire_matches,
        "models_run": [],
        "python": platform.python_version(),
        "machine": platform.machine(),
        "note": "timing blocks are wall-clock on the host that ran this; every other field is reproducible",
    }
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(
        json.dumps({"meta": meta, "runs": runs}, indent=1) + "\n", encoding="utf-8"
    )
    (out / "TREX.md").write_text(markdown(meta, runs, wire_matches), encoding="utf-8")
    print(
        f"wrote {out} in {time.time() - started:.1f}s; wire path identical to direct oracle: {wire_matches}"
    )
    if not all(wire_matches.values()):
        sys.exit("wire path diverged from the direct planner-oracle")


if __name__ == "__main__":
    main()
