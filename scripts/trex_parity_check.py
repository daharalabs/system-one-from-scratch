"""Check our lockstep loop against the upstream player in its own lockstep mode (needs a clone of CLM).

    git clone https://github.com/Contrastive-LM/CLM
    git -C CLM checkout 458fa3dcace4ea8b065289d03d4df12452ddd7aa
    uv run python scripts/trex_parity_check.py --upstream CLM/examples/t_rex

Upstream's ``Pilot`` and ``Arena`` run with a stub backend (planner-oracle, always-run or a seeded uniform
random pick, answering from the request text), and ``systemone.bench.trex.play`` runs the same decider on
the same seed. Deaths, scores, decision counts, agreement and every shield counter must match, for 5 seeds,
both course styles, shield on and off. CPU only; nothing is imported from the clone into our package.
"""

from __future__ import annotations

import argparse
import random
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from systemone.bench.trex import (
    AlwaysRunDecider,
    Decider,
    PlannerOracleDecider,
    UniformRandomDecider,
    play,
)

LOCKSTEP = 6
DURATION_S = 60.0


class StubBackend:
    """Upstream's backend interface (``ask``), answering as our deciders do."""

    name = model = detail = "stub"
    usd_per_token = 0.0
    inflight = 1

    def __init__(self, kind: str, seed: int) -> None:
        self.kind = kind
        self.rng = random.Random(f"trex-uniform-random-{seed}")

    def ask(self, state: str, questions: dict[str, Any]) -> tuple[dict[str, Any], float, int]:
        criteria = questions["action"]["criteria"]
        if self.kind == "oracle":
            best = next((a for a, text in criteria.items() if text.endswith(" Best.")), "run")
        elif self.kind == "run":
            best = "run"
        else:
            best = self.rng.choice(list(criteria))
        return {"action": {"probabilities": {a: float(a == best) for a in criteria}}}, 0.0, 0

    def close(self) -> None:
        pass


def upstream_run(modules: Any, kind: str, seed: int, shield: bool, style: str) -> dict[str, Any]:
    backend = StubBackend(kind, seed)
    planner = modules.Planner()

    class Brain:
        name = model = detail = "stub"
        usd_per_token = 0.0
        inflight = 1

        def think(self, snap: Any, timing: Any, prompt: str, guarded: bool) -> dict[str, Any]:
            return modules.think(planner, backend, snap, timing, prompt, guarded)  # type: ignore[no-any-return]

        def close(self) -> None:
            pass

    course = modules.StagedCourse(seed) if style == "staged" else None
    pilot = modules.Pilot(
        Brain(), guarded=shield, prompt="labeled", lockstep=LOCKSTEP, seed=seed, course=course
    )
    arena = modules.Arena([pilot], lockstep=LOCKSTEP)
    arena.start()
    while arena.game_frames[0] < int(DURATION_S * 60):
        arena.tick()
        pilot.game.drain_events()
        if pilot.waiting:
            time.sleep(0.0002)  # the upstream player thinks on a thread
    stats, game = pilot.stats, pilot.game
    out = {
        "deaths": game.deaths,
        "score": game.score,
        "scores": stats.scores + ([game.score] if not game.crashed else []),
        "decisions": stats.decisions,
        "agreement": round(stats.agreements / stats.decisions, 3) if stats.decisions else None,
        "vetoes": stats.interventions,
        "arrival_saves": stats.arrival_saves,
        "emergency_saves": stats.emergency_saves,
        "errors": stats.errors,
        "best_effort": stats.best_effort,
    }
    pilot.close()
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--upstream", type=Path, required=True, help="the clone's examples/t_rex directory")
    args = ap.parse_args()
    sys.path.insert(0, str(args.upstream))
    sys.setswitchinterval(0.001)
    from trex import brain, course, pilot, planner  # type: ignore[import-not-found]  # the clone's package

    class Modules:
        Planner = planner.Planner
        think = staticmethod(brain.think)
        Pilot = pilot.Pilot
        Arena = pilot.Arena
        StagedCourse = course.StagedCourse

    deciders: dict[str, Callable[[int], Decider]] = {
        "oracle": lambda seed: PlannerOracleDecider(),
        "run": lambda seed: AlwaysRunDecider(),
        "random": lambda seed: UniformRandomDecider(seed),
    }
    mismatches = 0
    for style in ("original", "staged"):
        for kind, make in deciders.items():
            for shield in (True, False):
                for seed in range(5):
                    up = upstream_run(Modules, kind, seed, shield, style)
                    r = play(
                        seed, make(seed), shield=shield, course_style=style, frames_per_decision=LOCKSTEP
                    )
                    ours = {
                        "deaths": r.deaths,
                        "score": r.score,
                        "scores": r.scores,
                        "decisions": r.decisions,
                        "agreement": r.agreement_with_planner,
                        "vetoes": r.vetoes,
                        "arrival_saves": r.arrival_saves,
                        "emergency_saves": r.emergency_saves,
                        "errors": r.errors,
                        "best_effort": r.best_effort_decisions,
                    }
                    same = up == ours
                    mismatches += not same
                    label = f"{style} {kind} shield={'on' if shield else 'off'} seed={seed}"
                    print(
                        f"{label}: {'match' if same else f'MISMATCH upstream={up} ours={ours}'}", flush=True
                    )
    print("all runs match upstream" if not mismatches else f"{mismatches} runs differ")
    return 1 if mismatches else 0


if __name__ == "__main__":
    raise SystemExit(main())
