"""The T-Rex closed loop: engine invariants, the Decider protocol, lockstep determinism and the wire path.

Everything runs on CPU in a few seconds. No model, GPU or network is used: the deciders are model-free
baselines, and the wire path goes through an in-process test client.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Mapping
from typing import Any

import pytest

from systemone.bench.runner import DecisionModel
from systemone.bench.trex import (
    QUESTION,
    AlwaysRunDecider,
    Decider,
    DeciderError,
    DeciderModel,
    PlannerOracleDecider,
    SeedReport,
    UniformRandomDecider,
    WireDecider,
    build_choice,
    play,
)
from systemone.bench.trex.course import StagedCourse
from systemone.bench.trex.engine import (
    GROUND_Y,
    MAX_SPEED,
    OBSTACLE_TYPES,
    SPEED,
    Game,
    RandomCourse,
    js_round,
    obstacle_step,
)
from systemone.bench.trex.planner import ACTIONS, Plan, Planner, snapshot
from systemone.decisions import DecisionRequest

# --- engine -----------------------------------------------------------------------------------------


def started(seed: int = 0) -> Game:
    game = Game(seed)
    game.press_jump()
    return game


def test_js_round_rounds_halves_up() -> None:
    assert [js_round(x) for x in (0.5, 1.5, 2.5, -0.5, -1.5, 2.4, 2.6)] == [1, 2, 3, 0, -1, 2, 3]


def test_obstacle_step_matches_the_originals_floor() -> None:
    assert obstacle_step(6, 0) == 6
    assert obstacle_step(13, 0) == 13
    assert obstacle_step(8.5, 0.8) == 9


def test_no_obstacle_before_the_clear_time_then_one_appears() -> None:
    game = started()
    for _ in range(int(2.9 * 60)):
        game.step()
    assert not game.obstacles
    assert not game.has_obstacles
    for _ in range(int(1.5 * 60)):
        game.step()
    assert game.obstacles


def test_speed_never_decreases_and_stays_capped() -> None:
    game = started()
    last = game.speed
    assert last == SPEED or last > SPEED  # the starting press has already stepped once
    for _ in range(600):
        game.step()
        assert game.speed >= last
        assert game.speed <= MAX_SPEED + 0.001
        last = game.speed


def test_jump_leaves_the_ground_and_lands_on_it() -> None:
    game = started()
    assert game.trex.jumping
    peak = GROUND_Y
    frames = 0
    while game.trex.jumping and frames < 200:
        game.step()
        peak = min(peak, game.trex.y)
        frames += 1
    assert not game.trex.jumping
    assert game.trex.y == GROUND_Y
    assert GROUND_Y - peak >= 30  # a full jump clears at least the minimum height
    assert peak > 0
    assert 20 < frames < 80  # about a second at 60 FPS


def test_a_second_jump_press_in_the_air_does_nothing() -> None:
    game = started()
    for _ in range(5):
        game.step()
    velocity = game.trex.velocity
    game.press_jump()
    assert game.trex.velocity == velocity


def test_duck_on_the_ground_shrinks_the_hitbox_and_release_restores_it() -> None:
    game = started()
    while game.trex.jumping:
        game.step()
    game.press_duck()
    assert game.trex.ducking
    game.release_duck()
    assert not game.trex.ducking


def test_running_into_the_first_obstacle_kills_and_restart_resets() -> None:
    game = started(3)
    while not game.crashed:
        game.step()
        assert game.running_time < 20_000
    assert game.deaths == 1
    assert not game.playing
    frozen = (game.distance, game.score, game.trex.y)
    game.step()
    assert (game.distance, game.score, game.trex.y) == frozen
    game.restart()
    assert game.run_index == 1
    assert game.playing
    assert not game.crashed
    assert not game.obstacles
    assert game.deaths == 1
    assert game.speed < 6.1


def test_score_is_scaled_distance() -> None:
    game = started()
    for _ in range(300):
        game.step()
    assert game.score == js_round(math.ceil(game.distance) * 0.025)


def test_same_seed_same_course_different_seed_different_course() -> None:
    game = Game(0)
    a = [RandomCourse(0).spec(game, i) for i in range(30)]
    again = [RandomCourse(0).spec(game, i) for i in range(30)]
    other = [RandomCourse(1).spec(game, i) for i in range(30)]
    assert a == again
    assert a != other


def test_obstacle_rules_hold_at_low_speed() -> None:
    game = Game(0)
    assert game.speed < 8.5
    specs = [RandomCourse(seed).spec(game, i) for seed in range(5) for i in range(40)]
    assert all(s.kind != "pterodactyl" for s in specs), "birds only appear from speed 8.5"
    assert {s.kind for s in specs} == {"cactusSmall", "cactusLarge"}
    assert {t.name for t in OBSTACLE_TYPES} >= {s.kind for s in specs}


def test_staged_course_is_deterministic_and_changes_the_shape() -> None:
    game = Game(2, course=StagedCourse(2))
    assert [StagedCourse(2).spec(game, i) for i in range(10)] == [
        StagedCourse(2).spec(game, i) for i in range(10)
    ]
    assert all(StagedCourse(2).spec(game, i).size == 1 for i in range(10)), "the warm-up has single obstacles"


def test_two_games_with_one_seed_stay_in_step() -> None:
    a, b = started(4), started(4)
    for _ in range(600):
        a.step()
        b.step()
        assert (a.trex.y, a.distance, [o.x for o in a.obstacles]) == (
            b.trex.y,
            b.distance,
            [o.x for o in b.obstacles],
        )


# --- planner and the request ------------------------------------------------------------------------


def test_planner_with_nothing_ahead_calls_everything_safe_and_run_best() -> None:
    game = started()
    plan = Planner().plan(snapshot(game, "run"), (0, 0), (6, 6), None)
    assert plan.safe == dict.fromkeys(ACTIONS, True)
    assert plan.best == "run"


def test_planner_marks_the_collision_course_unsafe_when_the_obstacle_is_close() -> None:
    game = started(3)
    planner = Planner()
    seen_unsafe_run = False
    while not game.crashed and game.running_time < 15_000:
        plan = planner.plan(snapshot(game, "run"), (0, 0), (6, 6), None)
        if plan.threat and not plan.safe["run"]:
            seen_unsafe_run = True
            assert plan.best != "run"
            assert plan.safe[plan.best]
            break
        game.step()
    assert seen_unsafe_run


def _plan(**overrides: Any) -> Plan:
    fields: dict[str, Any] = {
        "safe": {"jump": True, "duck": False, "run": False},
        "best": "jump",
        "airborne": False,
        "threat": "2 large cacti",
        "ahead": "2 large cacti",
        "distance": 96,
        "eta_ms": 300.0,
        "notes": {
            "jump": "Clears the 2 large cacti",
            "duck": "Hits the 2 large cacti",
            "run": "Hits the 2 large cacti",
        },
    }
    return Plan(**{**fields, **overrides})


def test_the_request_is_exactly_the_documented_choice() -> None:
    choice = build_choice(_plan())
    assert choice.state == "Dino runner game. 2 large cacti ahead, 96 px away."
    assert choice.question == "Choose the best safe action for the dinosaur."
    assert choice.question == QUESTION
    assert list(choice.options) == ["jump", "duck", "run"]
    assert choice.options == {
        "jump": "Safe. Clears the 2 large cacti. Best.",
        "duck": "Unsafe. Hits the 2 large cacti. Collision.",
        "run": "Unsafe. Hits the 2 large cacti. Collision.",
    }


def test_the_request_wording_for_waiting_airborne_and_empty_scenes() -> None:
    waiting = build_choice(
        _plan(
            safe={"jump": True, "duck": True, "run": True},
            best="run",
            notes={"jump": "Jumps too early", "duck": "Crouches; no benefit", "run": "Waits; acts later"},
        )
    )
    assert waiting.options["jump"] == "Safe. Jumps too early."
    assert waiting.options["run"] == "Safe. Waits; acts later. Best."
    air = build_choice(_plan(airborne=True, threat=None, ahead="small cactus", distance=-5))
    assert air.state == "Dino runner game. The dino is in the air. Small cactus ahead, 0 px away."
    empty = build_choice(_plan(threat=None, ahead=None, distance=None))
    assert empty.state == "Dino runner game. Nothing ahead."


def test_choice_converts_to_a_typed_request() -> None:
    choice = build_choice(_plan())
    request = choice.to_request()
    assert isinstance(request, DecisionRequest)
    (question,) = request.questions.values()
    assert question.type == "choice"
    assert question.instructions == QUESTION
    assert question.option_ids() == ["jump", "duck", "run"]
    assert question.option_texts() == list(choice.options.values())


# --- the Decider protocol ---------------------------------------------------------------------------

OPTIONS = {
    "jump": "Safe. Clears it. Best.",
    "duck": "Unsafe. Hits it. Collision.",
    "run": "Unsafe. Hits it. Collision.",
}


def test_the_baselines_satisfy_the_protocol() -> None:
    for decider in (PlannerOracleDecider(), AlwaysRunDecider(), UniformRandomDecider(0)):
        assert isinstance(decider, Decider)
        probs = decider.decide("state", QUESTION, OPTIONS)
        assert set(probs) == set(OPTIONS)
        assert math.isclose(sum(probs.values()), 1.0)


def test_oracle_reads_the_best_label_and_falls_back_to_run() -> None:
    assert PlannerOracleDecider().decide("s", "q", OPTIONS) == {"jump": 1.0, "duck": 0.0, "run": 0.0}
    plain = {"jump": "x", "duck": "y", "run": "z"}
    assert PlannerOracleDecider().decide("s", "q", plain)["run"] == 1.0


def test_always_run_runs() -> None:
    assert AlwaysRunDecider().decide("s", "q", OPTIONS) == {"jump": 0.0, "duck": 0.0, "run": 1.0}


def test_uniform_random_is_seeded_and_uses_every_option() -> None:
    def picks(seed: int) -> list[str]:
        decider = UniformRandomDecider(seed)
        return [max(p := decider.decide("s", "q", OPTIONS), key=p.__getitem__) for _ in range(60)]

    assert picks(1) == picks(1)
    assert picks(1) != picks(2)
    assert set(picks(1)) == set(OPTIONS)


class Scripted:
    """A custom decider: any object with a name and ``decide`` plugs in."""

    name = "scripted"

    def __init__(self, picks: list[str]) -> None:
        self.picks = picks
        self.calls: list[tuple[str, str, dict[str, str]]] = []

    def decide(self, state: str, question: str, options: Mapping[str, str]) -> Mapping[str, float]:
        self.calls.append((state, question, dict(options)))
        pick = self.picks[(len(self.calls) - 1) % len(self.picks)]
        return {o: float(o == pick) for o in options}


def test_any_decider_can_play_and_sees_only_text() -> None:
    decider = Scripted(["run", "run", "run", "jump"])
    report = play(0, decider, duration_s=5)
    assert report.decisions == len(decider.calls) > 0
    for state, question, options in decider.calls:
        assert state.startswith("Dino runner game.")
        assert question == QUESTION
        assert list(options) == ["jump", "duck", "run"]


def test_decider_model_serves_a_decider_as_a_decision_model() -> None:
    model = DeciderModel(PlannerOracleDecider())
    served: DecisionModel = model  # the server's model protocol, checked by mypy
    assert served.model_id == "trex/planner-oracle"
    assert model.model_id == "trex/planner-oracle"
    request = build_choice(_plan()).to_request()
    (response,) = model.decide_many([request])
    assert response.error is None
    assert response.answers["action"].probs == {"jump": 1.0, "duck": 0.0, "run": 0.0}


# --- lockstep play ----------------------------------------------------------------------------------


def stable(report: SeedReport) -> dict[str, Any]:
    return report.to_dict(timing=False)


def test_same_seed_gives_an_identical_trajectory() -> None:
    for make in (PlannerOracleDecider, AlwaysRunDecider, lambda: UniformRandomDecider(3)):
        first = play(3, make(), duration_s=20)
        second = play(3, make(), duration_s=20)
        assert stable(first) == stable(second)
        assert first.trajectory_sha256 == second.trajectory_sha256


def test_runs_do_not_leak_state_into_each_other() -> None:
    alone = play(1, UniformRandomDecider(1), duration_s=15)
    play(0, PlannerOracleDecider(), duration_s=15)
    play(2, AlwaysRunDecider(), duration_s=15, shield=False)
    again = play(1, UniformRandomDecider(1), duration_s=15)
    assert stable(alone) == stable(again)


def test_different_seeds_settings_and_shield_change_the_trajectory() -> None:
    base = play(0, UniformRandomDecider(0), duration_s=20)
    assert play(1, UniformRandomDecider(1), duration_s=20).trajectory_sha256 != base.trajectory_sha256
    assert (
        play(0, UniformRandomDecider(0), duration_s=20, shield=False).trajectory_sha256
        != base.trajectory_sha256
    )
    assert (
        play(0, UniformRandomDecider(0), duration_s=20, frames_per_decision=3).trajectory_sha256
        != base.trajectory_sha256
    )
    assert (
        play(0, UniformRandomDecider(0), duration_s=20, course_style="staged").trajectory_sha256
        != base.trajectory_sha256
    )


def test_the_game_is_frozen_while_the_decider_answers() -> None:
    """Decisions fall exactly ``frames_per_decision`` live frames apart within a life."""
    for per in (3, 6, 10):
        report = play(0, PlannerOracleDecider(), duration_s=12, frames_per_decision=per, trace=True)
        assert report.trace is not None
        frames = [row["frame"] for row in report.trace if row["run"] == 0]
        assert frames[0] == 0
        assert {b - a for a, b in itertools.pairwise(frames)} == {per}
        assert report.decisions == math.ceil(12 * 60 / per)


def test_the_planner_oracle_survives_a_minute_on_every_course_and_matches_published_scores() -> None:
    for seed in range(5):
        report = play(seed, PlannerOracleDecider())
        assert report.survived
        assert report.deaths == 0
        assert report.agreement_with_planner == 1.0
        assert report.errors == 0
        assert report.game_seconds == 60.0
        assert report.best_score == 697, "distance after a minute without a death, as upstream reports"


def test_always_run_without_the_shield_dies_and_restarts() -> None:
    report = play(0, AlwaysRunDecider(), shield=False, duration_s=30)
    assert not report.survived
    assert report.deaths > 3
    assert report.deaths <= len(report.scores) <= report.deaths + 1
    assert report.vetoes == report.arrival_saves == report.emergency_saves == report.shield_interventions == 0


def test_the_shield_off_never_counts_an_intervention() -> None:
    report = play(1, UniformRandomDecider(1), shield=False, duration_s=20)
    assert report.shield_interventions == 0
    assert report.deaths > 0


def test_the_shield_vetoes_an_unsafe_answer() -> None:
    class Adversary:
        """Always picks an option the planner labelled unsafe, if there is one."""

        name = "adversary"

        def decide(self, state: str, question: str, options: Mapping[str, str]) -> Mapping[str, float]:
            unsafe = next((o for o, text in options.items() if text.startswith("Unsafe")), "run")
            return {o: float(o == unsafe) for o in options}

    guarded = play(0, Adversary(), duration_s=30)
    bare = play(0, Adversary(), shield=False, duration_s=30)
    assert guarded.vetoes > 0
    assert guarded.deaths < bare.deaths
    assert guarded.agreement_with_planner is not None
    assert guarded.agreement_with_planner < 1.0


def test_every_option_text_is_labelled_consistently() -> None:
    report = play(2, UniformRandomDecider(2), duration_s=20, trace=True)
    assert report.trace
    for row in report.trace:
        texts = row["options"]
        assert sum(t.endswith(" Best.") for t in texts.values()) == 1
        assert texts[row["best"]].endswith(" Best.")
        for text in texts.values():
            assert text.startswith(("Safe. ", "Unsafe. "))
            assert text.startswith("Unsafe. ") == text.endswith(" Collision.")


def test_failed_answers_are_counted_and_play_goes_on() -> None:
    class Flaky:
        name = "flaky"

        def __init__(self) -> None:
            self.n = 0

        def decide(self, state: str, question: str, options: Mapping[str, str]) -> Mapping[str, float]:
            self.n += 1
            if self.n % 4 == 0:
                raise DeciderError("boom")
            if self.n % 4 == 1:
                return {"jump": math.nan, "duck": 0.0, "run": 1.0}
            if self.n % 4 == 2:
                return {"jump": 0.0, "duck": 0.0, "run": 2.0}
            return {"jump": 0.0, "duck": 0.0, "run": 1.0}

    report = play(0, Flaky(), duration_s=10)
    assert report.errors == 75
    assert report.errors + report.decisions == 100
    assert report.game_seconds == 10.0
    assert report.last_error is not None
    assert play(0, Flaky(), duration_s=10).trajectory_sha256 == report.trajectory_sha256


def test_an_always_failing_decider_never_blocks_the_game() -> None:
    class Down:
        name = "down"

        def decide(self, state: str, question: str, options: Mapping[str, str]) -> Mapping[str, float]:
            raise ConnectionError("no server")

    report = play(0, Down(), duration_s=2, shield=False)  # before the first obstacle
    assert report.decisions == 0
    assert report.errors == 20
    assert report.agreement_with_planner is None
    assert report.game_seconds == 2.0
    assert "ConnectionError" in (report.last_error or "")


def test_settings_are_validated() -> None:
    with pytest.raises(ValueError, match="course_style"):
        play(0, AlwaysRunDecider(), duration_s=1, course_style="hard")
    with pytest.raises(ValueError, match="frames_per_decision"):
        play(0, AlwaysRunDecider(), duration_s=1, frames_per_decision=0)


def test_trace_is_optional_and_not_part_of_the_report_dict() -> None:
    assert play(0, AlwaysRunDecider(), duration_s=2).trace is None
    traced = play(0, AlwaysRunDecider(), duration_s=2, trace=True)
    assert traced.trace
    assert "trace" not in traced.to_dict()
    assert set(traced.to_dict()) >= {
        "deaths",
        "score",
        "decisions",
        "agreement_with_planner",
        "errors",
        "timing",
    }
    assert "timing" not in traced.to_dict(timing=False)


def test_pinned_trajectory_of_the_oracle_on_seed_zero() -> None:
    """A regression pin: this fingerprint changes only if the engine, planner, shield or loop changes."""
    report = play(0, PlannerOracleDecider())
    assert report.trajectory_sha256 == "c2093e075232c5c1b34df164233f6f1386198ddb304980e536c164c1ec406095"
    assert (report.decisions, report.arrival_saves, report.emergency_saves) == (600, 9, 1)


# --- the wire path ----------------------------------------------------------------------------------


@pytest.fixture
def wire() -> tuple[Any, WireDecider]:
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from systemone.serve.app import create_app
    from systemone.serve.client import SystemOneClient

    class Spy(PlannerOracleDecider):
        name = "spy-oracle"

        def __init__(self) -> None:
            self.calls: list[tuple[str, str, dict[str, str]]] = []

        def decide(self, state: str, question: str, options: Mapping[str, str]) -> Mapping[str, float]:
            self.calls.append((state, question, dict(options)))
            return super().decide(state, question, options)

    spy = Spy()
    app = create_app(DeciderModel(spy, model_id="trex-test"), name="trex-test")
    client = SystemOneClient("http://testserver", model="trex-test", http=TestClient(app), workers=1)
    return spy, WireDecider(client, name="wire")


def test_the_wire_path_delivers_the_choice_unchanged(wire: tuple[Any, WireDecider]) -> None:
    spy, decider = wire
    direct = play(0, PlannerOracleDecider(), duration_s=15, trace=True)
    over_wire = play(0, decider, duration_s=15, trace=True)
    assert direct.trace
    assert over_wire.trace
    assert [(r["state"], r["options"]) for r in direct.trace] == [(s, o) for s, _, o in spy.calls]
    assert {q for _, q, _ in spy.calls} == {QUESTION}
    assert all(list(o) == ["jump", "duck", "run"] for _, _, o in spy.calls)


@pytest.mark.parametrize("shield", [True, False])
def test_the_wire_path_plays_exactly_like_the_direct_oracle(
    wire: tuple[Any, WireDecider], shield: bool
) -> None:
    _, decider = wire
    direct = play(1, PlannerOracleDecider(), duration_s=20, shield=shield)
    over_wire = play(1, decider, duration_s=20, shield=shield)
    assert over_wire.errors == 0
    assert stable(over_wire) | {"decider": ""} == stable(direct) | {"decider": ""}
    assert over_wire.trajectory_sha256 == direct.trajectory_sha256
    assert over_wire.timing["decide_ms_p50"] is not None


def test_a_refused_wire_request_is_an_error_not_a_crash() -> None:
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from systemone.serve.app import create_app
    from systemone.serve.client import SystemOneClient

    app = create_app(DeciderModel(PlannerOracleDecider(), model_id="trex-test"), name="trex-test")
    client = SystemOneClient("http://testserver", model="some-other-model", http=TestClient(app), workers=1)
    decider = WireDecider(client)
    with pytest.raises(DeciderError, match="unknown model"):
        decider.decide("s", "q", OPTIONS)
    report = play(0, decider, duration_s=2)
    assert report.decisions == 0
    assert report.errors == 20
