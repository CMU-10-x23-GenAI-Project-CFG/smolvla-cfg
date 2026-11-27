"""Guidance configuration shared by the pi0.5 (JAX) and SmolVLA (torch) samplers.

A spec is written as a comma-separated string, e.g. ``method=cfg,neg=train,w=2,sched=early,k=3``.

method   none    conditional sampler only (baseline)
         cag     CAG: two full samples from the same noise, mixed at the end, A = A0 + w (Ac - A0)
         cfg     per-step guidance on the velocity, v = v0 + w(tau) (vc - v0)            (Eq. 1)
         cfgpp   CFG++: interpolate the denoised estimate with lambda=w(tau), re-noise with eps_hat of v0  (Eq. 3)
         rcfgpp  Rectified-CFG++: conditional predictor half-step, guidance evaluated there, alpha = w (1-tau)^gamma
         acfg    adaptive CFG adapted to actions: negative branch re-noises the most uncertain chunk steps
neg      mask | empty | train | generic | other | absent | cond       (what the negative branch is conditioned on)
w        guidance strength (lambda for cfgpp, lambda_max for rcfgpp)
sched    const | early (guidance only in first k steps, plain conditional after) | table (per-step weights)
k        number of guided steps for sched=early
table    per-step weights separated by ':' (sched=table), first entry = first (noisiest) step
draws    A-CFG noise draws K;  ratio  A-CFG fraction of chunk steps re-noised
gamma    Rectified-CFG++ exponent
"""

import dataclasses
from typing import Tuple

METHODS = ("none", "cag", "cfg", "cfgpp", "rcfgpp", "acfg")
NEGATIVES = ("mask", "empty", "train", "generic", "other", "absent", "cond")
SCHEDULES = ("const", "early", "table")


@dataclasses.dataclass(frozen=True)
class Spec:
    method: str = "none"
    neg: str = "mask"
    w: float = 1.0
    sched: str = "const"
    k: int = 10
    table: Tuple[float, ...] = ()
    draws: int = 4
    ratio: float = 0.3
    gamma: float = 1.0
    num_steps: int = 10

    def __post_init__(self):
        assert self.method in METHODS, self.method
        assert self.neg in NEGATIVES, self.neg
        assert self.sched in SCHEDULES, self.sched
        if self.sched == "table":
            assert len(self.table) == self.num_steps, (self.table, self.num_steps)

    @property
    def needs_negative(self) -> bool:
        return self.method not in ("none",)

    def weights(self) -> Tuple[float, ...]:
        """Per-step strength, index 0 = first Euler step (tau = 1)."""
        n = self.num_steps
        if self.sched == "const":
            return (float(self.w),) * n
        if self.sched == "early":
            # outside the guided interval we fall back to the plain conditional velocity (w=1, or lambda=1 for CFG++)
            return tuple(float(self.w) if i < self.k else 1.0 for i in range(n))
        return tuple(float(x) for x in self.table)

    def name(self) -> str:
        return to_string(self)


_FIELDS = {f.name: f for f in dataclasses.fields(Spec)}


def parse(text: str) -> Spec:
    kwargs = {}
    for part in filter(None, (p.strip() for p in text.split(","))):
        key, value = part.split("=", 1)
        if key not in _FIELDS:
            raise KeyError(f"unknown spec field {key!r}")
        typ = _FIELDS[key].type
        if key == "table":
            kwargs[key] = tuple(float(x) for x in value.split(":"))
        elif typ in (float, "float"):
            kwargs[key] = float(value)
        elif typ in (int, "int"):
            kwargs[key] = int(value)
        else:
            kwargs[key] = value
    return Spec(**kwargs)


def to_string(spec: Spec) -> str:
    default = Spec()
    parts = [f"method={spec.method}"]
    for f in dataclasses.fields(Spec):
        if f.name == "method":
            continue
        v = getattr(spec, f.name)
        if v != getattr(default, f.name):
            parts.append(f"{f.name}={':'.join(f'{x:g}' for x in v) if f.name == 'table' else v}")
    return ",".join(parts)
