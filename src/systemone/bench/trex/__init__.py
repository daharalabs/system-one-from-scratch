"""A closed-loop T-Rex runner for decision models, played on CPU in deterministic lockstep.

``engine``, ``planner``, ``safety`` and ``course`` are ported from the open CLM repository's T-Rex example
(Apache-2.0; see ``NOTICE``). ``prompt``, ``deciders`` and ``loop`` are ours: the request a model answers
(a Choice of jump / duck / run), the :class:`Decider` protocol any model plugs into, and a synchronous
lockstep loop in which the game is frozen while the decider answers.
"""

from systemone.bench.trex.deciders import (
    AlwaysRunDecider,
    Decider,
    DeciderError,
    DeciderModel,
    PlannerOracleDecider,
    UniformRandomDecider,
    WireDecider,
)
from systemone.bench.trex.loop import SeedReport, play
from systemone.bench.trex.prompt import QUESTION, Choice, build_choice

__all__ = [
    "QUESTION",
    "AlwaysRunDecider",
    "Choice",
    "Decider",
    "DeciderError",
    "DeciderModel",
    "PlannerOracleDecider",
    "SeedReport",
    "UniformRandomDecider",
    "WireDecider",
    "build_choice",
    "play",
]
