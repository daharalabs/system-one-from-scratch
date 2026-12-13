"""The closed loop in deterministic lockstep: the game is frozen while the decider answers.

The loop is ours; its semantics follow the upstream player's lockstep mode (CLM ``examples/t_rex``,
Apache-2.0; see ``NOTICE``), so a run is reproducible on CPU whatever the speed of the host or the decider:

1. Every ``frames_per_decision`` game frames (and at the start of every run) the planner labels jump, duck
   and run safe or unsafe for an answer that lands at once and is followed by another ``frames_per_decision``
   frames later. The labels become a :class:`~systemone.bench.trex.prompt.Choice`.
2. The decider answers with a probability per option. Its most probable option is the *proposal*; ties go to
   the earlier of jump, duck, run.
3. With the shield on, a proposal the planner labelled unsafe is replaced by the decider's most probable safe
   option (a *veto*), and the chosen action is checked again by the arrival check (:func:`protect`), which may
   replace it (an *arrival save*). Before every frame an emergency check may change the held keys before a
   collision (an *emergency save*). With the shield off, the proposal stands and neither check runs.
4. The action is applied, and the game then runs ``frames_per_decision`` frames with the keys held.

A decider that raises, or returns a probability outside [0, 1], counts as an error: the keys stay as they were
and the game plays on. A crash restarts the course after 1.5 s of game time; those frames do not count toward
the duration. The run ends after ``duration_s`` seconds of live play (60 FPS), as upstream's does.

Wall-clock fields (``timing``) depend on the host; every other field of a :class:`SeedReport` is a pure
function of the seed, the decider's answers and the settings.
"""

from __future__ import annotations

import hashlib
import math
import time
from dataclasses import dataclass, field
from typing import Any

from systemone.bench.trex.course import StagedCourse
from systemone.bench.trex.deciders import Decider
from systemone.bench.trex.engine import FPS, Game
from systemone.bench.trex.planner import ACTIONS, Planner, snapshot
from systemone.bench.trex.prompt import build_choice
from systemone.bench.trex.safety import protect

RESTART_DELAY_MS = 1500
DEFAULT_FRAMES_PER_DECISION = 6
COURSE_STYLES = ("original", "staged")


def percentile(values: list[float], q: float) -> float | None:
    """Nearest-rank percentile, as upstream computes it."""
    if not values:
        return None
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(q * len(ordered)))]


def same_effect(a: str, b: str, airborne: bool) -> bool:
    """Mid-air, jump and run do the same thing."""
    return a == b or (airborne and {a, b} <= {"jump", "run"})


@dataclass
class SeedReport:
    """What one 60 s course produced. ``trajectory_sha256`` fingerprints every decision and the end state."""

    seed: int
    decider: str
    shield: bool
    frames_per_decision: int
    course_style: str
    duration_s: float
    survived: bool
    deaths: int
    score: int
    best_score: int
    scores: list[int]
    decisions: int
    agreement_with_planner: float | None
    vetoes: int
    arrival_saves: int
    emergency_saves: int
    shield_interventions: int
    errors: int
    last_error: str | None
    best_effort_decisions: int
    game_seconds: float
    trajectory_sha256: str
    timing: dict[str, float | None] = field(default_factory=dict)
    trace: list[dict[str, Any]] | None = None

    def to_dict(self, *, timing: bool = True) -> dict[str, Any]:
        out = {k: v for k, v in self.__dict__.items() if k != "trace"}
        if not timing:
            out.pop("timing")
        return out


def _checked(probabilities: Any) -> dict[str, float]:
    values = {a: float(probabilities.get(a, 0.0)) for a in ACTIONS}
    if any(not math.isfinite(v) or not 0 <= v <= 1 for v in values.values()):
        raise ValueError(f"invalid probability: {dict(probabilities)}")
    return values


class _Pilot:
    """The held keys and the game, with upstream's key handling (apply / enforce / emergency)."""

    def __init__(self, game: Game) -> None:
        self.game = game
        self.held = "run"

    def apply(self, action: str) -> None:
        game = self.game
        if action == "jump":
            if not game.trex.jumping:
                if game.trex.ducking:
                    game.release_duck()
                game.press_jump()
            self.held = "run"
        else:
            self.held = action

    def enforce(self) -> None:
        """Hold the keys the last answer asked for, frame by frame."""
        game, trex = self.game, self.game.trex
        if not game.playing or game.crashed:
            return
        if self.held == "duck":
            if trex.jumping:
                if not trex.speed_drop:
                    game.press_duck()
            elif not trex.ducking:
                game.press_duck()
        elif trex.speed_drop or (not trex.jumping and trex.ducking):
            game.release_duck()

    def reset_run(self) -> None:
        self.held = "run"


def play(
    seed: int,
    decider: Decider,
    *,
    shield: bool = True,
    duration_s: float = 60.0,
    frames_per_decision: int = DEFAULT_FRAMES_PER_DECISION,
    course_style: str = "original",
    trace: bool = False,
) -> SeedReport:
    """Play one seeded course in lockstep and report it."""
    if course_style not in COURSE_STYLES:
        raise ValueError(f"course_style must be one of {COURSE_STYLES}, not {course_style!r}")
    if frames_per_decision < 1:
        raise ValueError("frames_per_decision must be at least 1")
    game = Game(seed, course=StagedCourse(seed) if course_style == "staged" else None)
    pilot = _Pilot(game)
    planner = Planner()
    timing = ((0, 0), (frames_per_decision, frames_per_decision), None)

    decisions = agreements = vetoes = arrival_saves = emergency_saves = errors = best_effort = 0
    last_error: str | None = None
    decide_ms: list[float] = []
    plan_ms: list[float] = []
    scores: list[int] = []
    rows: list[dict[str, Any]] | None = [] if trace else None
    digest = hashlib.sha256()

    target = int(duration_s * FPS)
    live = 0  # frames of live play stepped so far (crash waits do not count)
    since = frames_per_decision  # a decision is due as soon as play starts
    game.press_jump()  # the upstream arena's start

    while live < target:
        if game.crashed:
            game.step()
            if game.crash_ms >= RESTART_DELAY_MS:
                scores.append(game.score)
                pilot.reset_run()
                since = frames_per_decision
                game.restart()
            continue

        if game.playing and since >= frames_per_decision:
            since = 0
            snap = snapshot(game, pilot.held)
            started = time.perf_counter()
            plan = planner.plan(snap, *timing)
            plan_ms.append((time.perf_counter() - started) * 1000)
            choice = build_choice(plan)
            started = time.perf_counter()
            try:
                p = _checked(decider.decide(choice.state, choice.question, choice.options))
            except Exception as error:  # keep playing on a failed answer; count it
                errors += 1
                last_error = f"{type(error).__name__}: {error}"[:200]
                digest.update(f"{live}|{game.run_index}|error\n".encode())
            else:
                decide_ms.append((time.perf_counter() - started) * 1000)
                proposed = max(ACTIONS, key=lambda a: (p[a], -ACTIONS.index(a)))
                allowed = plan.safe_actions
                executed = proposed
                if shield and allowed and proposed not in allowed:
                    executed = max(allowed, key=p.__getitem__)
                vetoed = executed != proposed
                saved = False
                if shield:
                    arrived = protect(snapshot(game, pilot.held), executed)
                    saved = arrived != executed
                    executed = arrived
                decisions += 1
                best_effort += not plan.robust
                agreements += same_effect(proposed, plan.best, plan.airborne)
                vetoes += vetoed
                arrival_saves += saved
                digest.update(
                    f"{live}|{game.run_index}|{proposed}|{executed}|{int(vetoed)}{int(saved)}\n".encode()
                )
                if rows is not None:
                    rows.append(
                        {
                            "frame": live,
                            "run": game.run_index,
                            "state": choice.state,
                            "options": choice.options,
                            "probabilities": p,
                            "proposed": proposed,
                            "executed": executed,
                            "best": plan.best,
                            "vetoed": vetoed,
                            "arrival_saved": saved,
                        }
                    )
                pilot.apply(executed)

        if shield and not game.crashed and game.playing:
            emergency = protect(snapshot(game, pilot.held), pilot.held)
            if emergency != pilot.held:
                pilot.apply(emergency)
                emergency_saves += 1
        pilot.enforce()
        game.step()
        since += 1
        live += 1

    digest.update(f"end|{live}|{game.score}|{game.deaths}|{scores}|{game.run_index}\n".encode())
    best_score = max([*scores, game.score])
    final = [*scores, game.score] if not game.crashed else scores
    return SeedReport(
        seed=seed,
        decider=decider.name,
        shield=shield,
        frames_per_decision=frames_per_decision,
        course_style=course_style,
        duration_s=duration_s,
        survived=game.deaths == 0,
        deaths=game.deaths,
        score=game.score,
        best_score=best_score,
        scores=final,
        decisions=decisions,
        agreement_with_planner=round(agreements / decisions, 3) if decisions else None,
        vetoes=vetoes,
        arrival_saves=arrival_saves,
        emergency_saves=emergency_saves,
        shield_interventions=vetoes + arrival_saves + emergency_saves,
        errors=errors,
        last_error=last_error,
        best_effort_decisions=best_effort,
        game_seconds=round(live / FPS, 1),
        trajectory_sha256=digest.hexdigest(),
        timing={
            "decide_ms_p50": _round(percentile(decide_ms, 0.5)),
            "decide_ms_p95": _round(percentile(decide_ms, 0.95)),
            "decide_ms_mean": _round(sum(decide_ms) / len(decide_ms)) if decide_ms else None,
            "plan_ms_p50": _round(percentile(plan_ms, 0.5)),
            "plan_ms_p95": _round(percentile(plan_ms, 0.95)),
        },
        trace=rows,
    )


def _round(value: float | None) -> float | None:
    return None if value is None else round(value, 3)
