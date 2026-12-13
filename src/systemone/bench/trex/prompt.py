"""The request a model answers at each decision: one Choice, worded exactly as the upstream README shows.

    state:    Dino runner game. 2 large cacti ahead, 96 px away.
    question: Choose the best safe action for the dinosaur.
      jump: Safe. Clears the 2 large cacti. Best.
      duck: Unsafe. Hits the 2 large cacti. Collision.
      run:  Unsafe. Hits the 2 large cacti. Collision.

The wording follows the upstream ``labeled`` prompt (CLM ``examples/t_rex/trex/backends.py``, Apache-2.0).
The planner's labels are in the option texts, so the request does not need the planner to be read: a model
sees only text.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from systemone.bench.trex.planner import ACTIONS, Plan
from systemone.decisions import DecisionRequest, Question

QUESTION = "Choose the best safe action for the dinosaur."
QUESTION_NAME = "action"


@dataclass(frozen=True)
class Choice:
    """One decision: a state, a question and the described options, keyed jump / duck / run."""

    state: str
    question: str
    options: dict[str, str]

    def to_request(self) -> DecisionRequest:
        """The same decision as a typed request, for any ``/v1/systemone``-compatible model."""
        return DecisionRequest(
            state=self.state,
            questions={
                QUESTION_NAME: Question(type="choice", instructions=self.question, criteria=self.options)
            },
        )


def situation(plan: Any) -> str:
    if plan.threat:
        ahead = f"{plan.threat[0].upper()}{plan.threat[1:]} ahead, {max(plan.distance, 0)} px away."
    elif plan.distance is not None and plan.ahead:
        ahead = f"{plan.ahead[0].upper()}{plan.ahead[1:]} ahead, {max(plan.distance, 0)} px away."
    else:
        ahead = "Nothing ahead."
    return f"The dino is in the air. {ahead}" if plan.airborne else ahead


def build_choice(plan: Plan) -> Choice:
    """The Choice for a plan. The best action carries ``Best.``; unsafe ones say ``Collision.``"""
    notes = plan.notes
    options = {
        a: f"Safe. {notes[a]}. Best."
        if a == plan.best
        else f"Safe. {notes[a]}."
        if plan.safe[a]
        else f"Unsafe. {notes[a]}. Collision."
        for a in ACTIONS
    }
    return Choice(state=f"Dino runner game. {situation(plan)}", question=QUESTION, options=options)
