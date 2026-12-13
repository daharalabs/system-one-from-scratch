# Ported from https://github.com/Contrastive-LM/CLM
# (Contrastive-LM/CLM, Apache-2.0, commit 458fa3dcace4ea8b065289d03d4df12452ddd7aa,
# examples/t_rex/trex/course.py),
# which took it from https://github.com/virajbhartiya/laya-vs-jev (Apache-2.0). Game rules and constants
# follow Chromium's offline dino game (BSD-3-Clause). Behaviour is kept as upstream; changes are limited to
# formatting and lint fixes. See NOTICE in this directory.
#
# Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in
# compliance with the License. You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software distributed under the License is
# distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and limitations under the License.

"""A shared difficulty curve that stays within the original obstacle rules."""

from dataclasses import replace

from .engine import RandomCourse


def phase(game):
    # Birds become legal at speed 8.5; never advertise them before they can spawn.
    if game.obstacle_index < 3 or game.speed < 7:
        return {"name": "Warm-up", "gap_floor": 0.85, "hint": "Easy jumps, room to recover"}
    if game.speed < 8.5:
        return {"name": "Sprint", "gap_floor": 0.55, "hint": "Build a clean survival streak"}
    if game.speed < 9.1:
        return {"name": "Bird attack", "gap_floor": 0.45, "hint": "Watch the height: jump or duck"}
    return {"name": "Final challenge", "gap_floor": 0.25, "hint": "Mixed obstacles, tighter timing"}


def shape(spec, game):
    stage = phase(game)
    size = 1 if stage["name"] == "Warm-up" else spec.size
    return replace(spec, size=size, gap=max(spec.gap, stage["gap_floor"]))


class StagedCourse:
    """Deterministic random course with recovery space and themed bird sequences."""

    def __init__(self, seed):
        self.base = RandomCourse(seed)

    def spec(self, game, index, source="random"):
        spec = self.base.spec(game, index, source)
        if phase(game)["name"] == "Bird attack" and not game.too_many("pterodactyl"):
            spec = replace(spec, kind="pterodactyl", size=1, y=(75, 50, 100)[index % 3])
        return shape(spec, game)
