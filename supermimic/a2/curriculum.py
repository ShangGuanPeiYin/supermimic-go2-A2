"""A2 stage selection and held-out promotion checks, independent of training clocks."""

from dataclasses import dataclass

BASIC = ("flat", "ramp_up", "ramp_down", "bumps", "step_up", "step_down", "boxes")


@dataclass(frozen=True)
class Course:
    name: str
    level: int = 0
    flights: int = 1

    @property
    def key(self):
        return f"{self.name}:L{self.level + 1}:F{self.flights}"


class Curriculum:
    def __init__(self, stage=0, level=0):
        if stage not in range(4) or level not in range(6):
            raise ValueError("Invalid A2 stage or level")
        self.stage, self.level = stage, level
        self.streak = self.checks = 0
        self.completed = False

    @property
    def active(self):
        if self.stage == 0:
            return [Course("flat")]
        if self.stage == 1:
            return [Course(name) for name in BASIC]
        return [
            Course(name, self.level, 1 if self.stage == 2 else 2)
            for name in ("stairs_up", "stairs_down")
        ]

    def draw(self, rng):
        if self.stage == 0 or rng.random() >= 0.25:
            return rng.choice(self.active)
        old = [Course(name) for name in (BASIC if self.stage >= 2 else ("flat",))]
        levels = self.level if self.stage == 2 else (6 if self.stage == 3 else 0)
        old.extend(
            Course(name, level)
            for level in range(levels)
            for name in ("stairs_up", "stairs_down")
        )
        return rng.choice(old)

    def update(self, counts, required_keys=None):
        """Each key reports independent (passed, attempted) promotion episodes."""
        self.checks += 1
        keys = (
            required_keys if required_keys is not None else [c.key for c in self.active]
        )
        passed = all(
            key in counts
            and counts[key][1] >= 100
            and counts[key][0] >= 0.85 * counts[key][1]
            for key in keys
        )
        self.streak = self.streak + 1 if passed else 0
        if self.streak < 2 or self.completed:
            return False
        self.streak = 0
        if self.stage <= 1:
            self.stage += 1
        elif self.stage == 2 and self.level < 5:
            self.level += 1
        elif self.stage == 2:
            self.stage = 3
        else:
            self.completed = True
        return True

    def state_dict(self):
        return dict(vars(self))

    @classmethod
    def restore(cls, state):
        obj = cls(state["stage"], state["level"])
        obj.streak, obj.checks, obj.completed = (
            state["streak"],
            state["checks"],
            state["completed"],
        )
        return obj
