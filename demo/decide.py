"""The stopping rule: after every pair of images say accept / acquire more / invalid. Used by the notebook, the replay and table.py.

    from demo import methods as M, decide as D
    s = M.scene(M.EVAL0); rule = D.Decider("network")        # or "classical" (same rule, own calibration), or "network+classical" (the network, checked against best classical)
    for n in range(2, M.MAX_PAIRS + 1):                      # one pair = 1 object + 1 reference image
        result, seen = D.look("network", M.first(s, n), s.side)     # result: M.Result (phase map, ...); seen: the few numbers the rule may use
        d = rule.step(seen)                                  # d.value, d.lo, d.hi (95 % interval), d.prob = P(|error| <= 0.03 rad), d.action, d.reason
        if d.done: break                                     # action "accept" or "invalid"
    # or all in one:  for result, d in D.replay("network", s.stack, s.side): ...

look and replay take run=, a function called like M.run(method, stack, side) that returns an M.Result (default M.run). A function that also fills in
Result.sigma, such as one built on demo/confidence.py, gives the decision and the error bar per pixel from one pass of the network.

The rule never gets the truth. action is one of D.ACCEPT, D.MORE, D.INVALID. d.frames = 2 n.
The numbers of the rule (demo/decide.json, one entry per method and network) come from calibration scenes only: demo/table.py calibrate."""
import json, math, sys
from dataclasses import dataclass
from pathlib import Path

if str(Path(__file__).resolve().parents[1]) not in sys.path: sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from scipy.stats import t as student
from demo import methods as M

ACCEPT, MORE, INVALID = "accept", "acquire more", "invalid"
FILE = Path(__file__).with_suffix(".json")
MIN_CONTRAST = 0.08                            # of the stripes, as in the starter


@dataclass
class Decision:
    n: int                                     # pairs used so far
    value: float                               # rad
    lo: float                                  # calibrated 95 % interval
    hi: float
    prob: float                                # P(|error| <= 0.03 rad)
    action: str
    reason: str

    @property
    def done(self): return self.action != MORE

    @property
    def frames(self): return 2 * self.n


# PROVISIONAL numbers until the calibration is done. The interface stays.
DEFAULT = dict(weights=dict(one=0.0, spread=1.0), dof=3.0, limit=0.014, widen=1.0, gain=None, centre="value")


def tag(method, model=None): return {"network": f"network {model or M.MODEL}", "network+classical": f"network {model or M.MODEL} + classical"}.get(method, method)


def look(method, stack, side, run=M.run):
    """One method on the images recorded so far -> its result, and what the rule may see of it"""
    r = run("network" if method == "network+classical" else method, stack, side); v = M.starter_pairs(stack, side)[1]
    seen = dict(n=len(stack) // 2, value=r.value, own=r.extra.get("own", r.value), spread=r.half_width, contrast=float(np.median(v)))
    if method == "network+classical": c = run("classical", stack, side); seen.update(other_spread=c.half_width, other_value=c.value)      # the network checked against best classical
    return r, seen


def features(seen):
    """Measurable numbers from which the size of the error is predicted (logarithms, so that effects multiply). Numbers or arrays.
    spread: the method's own standard error; n: number of pairs; contrast: of the stripes; gap: how far the two values of the network (centre of its density, read off its image) lie apart;
    for "network+classical" also other: best classical's own standard error, apart: distance between the network's and best classical's value"""
    return dict(one=np.ones_like(seen["spread"]), spread=np.log(seen["spread"] / 3.182), n=np.log(np.asarray(seen["n"]) / 16), contrast=np.log(np.maximum(seen["contrast"], 0.02)), gap=np.log(np.hypot(seen["value"] - seen["own"], 0.005)),
                **(dict(other=np.log(seen["other_spread"] / 3.182), apart=np.log(np.hypot(seen["value"] - seen["other_value"], 0.005))) if "other_spread" in seen else {}))


class Decider:
    def __init__(self, method, rule=None, model=None, tol=None):
        """tol: acceptable error of the value in rad (default 0.03, the calibrated one). Another tol keeps the calibrated confidence: the limit on sigma scales with it (not calibrated separately)."""
        self.method, self.tol = method, float(tol or M.TOL); saved = json.loads(FILE.read_text()) if FILE.exists() else {}
        self.rule = {**DEFAULT, **(rule or saved.get(tag(method, model), {}))}; self.history = []

    def sigma(self, seen):
        """Predicted size of the error, rad: the error divided by it follows a Student t distribution"""
        f = features(seen); return float(np.exp(sum(w * f[k] for k, w in self.rule["weights"].items())))

    def step(self, seen):
        r, n, s = self.rule, seen["n"], self.sigma(seen); x = (seen["value"] + seen["own"]) / 2 if r["centre"] == "both" else seen[r["centre"]]; h = float(r["widen"] * student.ppf(0.975, r["dof"]) * s)
        lim = r["limit"] * self.tol / M.TOL; p = float(2 * student.cdf(self.tol / s, r["dof"]) - 1); say = lambda a, why: Decision(n, x, x - h, x + h, p, a, why)
        if seen["contrast"] < MIN_CONTRAST: d = say(INVALID, f"no usable stripes: contrast {seen['contrast']:.2f}, needed {MIN_CONTRAST}")
        elif s <= lim: d = say(ACCEPT, f"precise enough: within {self.tol} rad with probability {100*p:.0f} %")
        elif n >= M.MAX_PAIRS: d = say(INVALID, f"budget used up without reaching the precision (interval +-{h:.3f} rad after {n} pairs)")
        elif r["gain"] and s * r["gain"][str(n)] > lim: d = say(INVALID, f"more images will not help: +-{h:.3f} rad now, at best about +-{h*r['gain'][str(n)]:.3f} rad after {M.MAX_PAIRS} pairs")
        else: d = say(MORE, f"not precise enough yet: +-{h:.3f} rad, within {self.tol} rad with probability {100*p:.0f} %")
        self.history.append(d); return d


def replay(method, stack, side, rule=None, run=M.run):
    """Pairs arrive one by one (stack: 16 object images, then 16 reference images). Yields (result, decision) and stops when the decision is final."""
    d = Decider(method, rule)
    for n in range(2, len(stack) // 2 + 1):
        r, seen = look(method, M.first(stack, n), side, run); q = d.step(seen); yield r, q
        if q.done: return
