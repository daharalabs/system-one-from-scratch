"""Deciders: anything that turns a Choice into option probabilities can play.

A :class:`Decider` sees only text (a state, a question and the option texts) and returns a probability per
option id, exactly like a ``/v1/systemone`` model. The baselines here need no model and no GPU:

* :class:`PlannerOracleDecider` reads the planner's own ``Best.`` label out of the option texts;
* :class:`AlwaysRunDecider` never acts;
* :class:`UniformRandomDecider` picks one option uniformly at random, from a seeded stream;
* :class:`WireDecider` asks any ``/v1/systemone`` server through :class:`systemone.serve.SystemOneClient`.

:class:`DeciderModel` goes the other way: it serves any decider as a decision model, so the wire path can be
exercised end to end with an in-process test server.
"""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from typing import Protocol, runtime_checkable

from systemone.bench.trex.prompt import QUESTION_NAME, Choice
from systemone.decisions import Answer, DecisionRequest, ModelResponse
from systemone.serve.client import SystemOneClient

BEST_SUFFIX = " Best."


class DeciderError(RuntimeError):
    """A decider could not answer. The loop counts it, keeps the held keys and plays on."""


@runtime_checkable
class Decider(Protocol):
    """State text, question and option texts in; one probability per option id out."""

    @property
    def name(self) -> str: ...

    def decide(self, state: str, question: str, options: Mapping[str, str]) -> Mapping[str, float]: ...


def _one_hot(options: Mapping[str, str], chosen: str) -> dict[str, float]:
    return {option: float(option == chosen) for option in options}


class PlannerOracleDecider:
    """Picks the option whose text ends in ``Best.``: the planner's own recommendation, read from the text."""

    name = "planner-oracle"

    def decide(self, state: str, question: str, options: Mapping[str, str]) -> Mapping[str, float]:
        best = next((option for option, text in options.items() if text.endswith(BEST_SUFFIX)), None)
        if best is None:
            best = "run" if "run" in options else next(iter(options))
        return _one_hot(options, best)


class AlwaysRunDecider:
    """Never jumps or ducks."""

    name = "always-run"

    def decide(self, state: str, question: str, options: Mapping[str, str]) -> Mapping[str, float]:
        return _one_hot(options, "run" if "run" in options else next(iter(options)))


class UniformRandomDecider:
    """One option, uniformly at random, from its own seeded stream (one-hot, so there are no ties)."""

    def __init__(self, seed: int) -> None:
        self.seed = seed
        self._rng = random.Random(f"trex-uniform-random-{seed}")

    @property
    def name(self) -> str:
        return "uniform-random"

    def decide(self, state: str, question: str, options: Mapping[str, str]) -> Mapping[str, float]:
        return _one_hot(options, self._rng.choice(list(options)))


class WireDecider:
    """Asks a ``/v1/systemone`` server through our client. A failed or empty answer raises DeciderError."""

    def __init__(self, client: SystemOneClient, name: str = "wire") -> None:
        self.client = client
        self._name = name

    @property
    def name(self) -> str:
        return self._name

    def decide(self, state: str, question: str, options: Mapping[str, str]) -> Mapping[str, float]:
        request = Choice(state=state, question=question, options=dict(options)).to_request()
        response = self.client.decide(request)
        answer = response.answers.get(QUESTION_NAME)
        if response.error is not None or answer is None:
            raise DeciderError(response.error or "no answer returned")
        return answer.probs


class DeciderModel:
    """Serves a :class:`Decider` as a decision model (``systemone.bench.runner.DecisionModel``)."""

    def __init__(self, decider: Decider, model_id: str | None = None) -> None:
        self.decider = decider
        self._model_id = model_id or f"trex/{decider.name}"

    @property
    def model_id(self) -> str:
        return self._model_id

    def decide_many(self, requests: Sequence[DecisionRequest]) -> list[ModelResponse]:
        responses = []
        for request in requests:
            state = request.state if isinstance(request.state, str) else str(request.state)
            answers = {}
            for name, question in request.questions.items():
                options = dict(zip(question.option_ids(), question.option_texts(), strict=True))
                probs = self.decider.decide(state, question.instructions, options)
                answers[name] = Answer(probs=dict(probs))
            responses.append(ModelResponse(answers=answers))
        return responses
