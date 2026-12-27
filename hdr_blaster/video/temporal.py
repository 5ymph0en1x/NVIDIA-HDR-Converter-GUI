"""Temporal stabilisation: from per-frame measurements to flicker-free parameters.

The first pass of a conversion records, for every frame, what the engine
measured on it (a :class:`RenderParams`). Used as they are, those values change
a little from one frame to the next and the picture flickers. This module turns
the sequence into one that moves smoothly inside a shot and jumps only at cuts.

Each recorded key follows one rule, by nature:

``log_level``   multiplicative quantities (exposure, keys): smoothed in the log domain
``level``       additive quantities (amounts, weights, the neural grid): smoothed
``upper``       maxima used to normalise: sliding maximum, then smoothed, so the
                value never drops below what any nearby frame needs
``lower``       minima used to normalise: the mirror image
``vote``        yes/no branch choices: majority over the shot

Smoothing has no lag (the future is known) and works in seconds, because recordings
have an irregular frame rate.

The future a frame needs is short: a second and a half. :class:`WhileTheyCome` gives the
same parameters, to the last bit, while the frames are still being measured, for a
conversion that reads its file once. :func:`detect_cuts` and :func:`stabilise`, which take
the whole recording, say what these parameters are and remain the reference.
"""
import re
from bisect import bisect_left, bisect_right
from collections import deque
from typing import Callable, Dict, List, Sequence

import torch
import torch.nn.functional as F

from ..engine import params as _params_module
from ..engine.params import RenderParams

KEY_POLICY: Dict[str, str] = {
    "scene.peak": "upper",
    "lut3d.weights": "level",
    "neural.grid": "level",
    "edge.in_max": "upper",
    "edge.mag_max": "upper",
    "edge.out_max": "upper",
    "edge.in_min": "lower",
    "edge.out_min": "lower",
    "adaptive.extreme_highlights": "vote",
    "adaptive.shadow_recovery": "vote",
}

SIGNATURE_SIZE = (9, 16)          # rows, columns of the luma thumbnail
CUT_THRESHOLD = 0.06              # mean absolute change of the thumbnail, in PQ code value (0..1)
CUT_RATIO = 4.0                   # ...and this many times the recent frame-to-frame change
_LOG_FLOOR = 1e-12
_LARGE_VALUE = 64                 # values bigger than this many numbers are smoothed with a running sum
_LOOK_FRAMES = 4                  # frames on each side used to decide whether a change lasts


def documented_keys() -> set:
    """The keys listed in the docstring of ``engine/params.py``."""
    return set(re.findall(r"``([a-z0-9_]+\.[a-z0-9_.]+)``", _params_module.__doc__))


def thumbnail(y: torch.Tensor, bit_depth: int = 10) -> torch.Tensor:
    """A tiny luma thumbnail of a frame, where the frame is, in PQ code value 0..1.

    PQ is close to perceptually uniform, so plain differences of code values are a
    fair measure of how much the picture changed.
    """
    plane = y.to(torch.float32)[None, None] / float((1 << bit_depth) - 1)
    return F.adaptive_avg_pool2d(plane, SIGNATURE_SIZE).flatten()


def frame_signature(y: torch.Tensor, bit_depth: int = 10) -> torch.Tensor:
    """The :func:`thumbnail` of a frame, on the CPU: what :func:`detect_cuts` compares."""
    return thumbnail(y, bit_depth).cpu()


def _is_cut(i: int, change: Sequence[float], cuts: List[int], pictures: Callable[[int, int], torch.Tensor],
            threshold: float, ratio: float) -> bool:
    """Whether a shot begins at frame ``i``, the ones before it being known: the rule of
    :func:`detect_cuts`. ``pictures(a, b)``: the thumbnails of the frames a to b."""
    value = change[i]
    if value <= threshold:
        return False
    recent = [change[j] for j in range(max(1, i - 10), i) if j not in cuts]
    usual = sorted(recent)[len(recent) // 2] if recent else 0.0
    if value <= ratio * usual:
        return False
    # The typical look on each side: an element-wise median over an even number of
    # frames ignores a single flash and sees a strobe as the same on both sides.
    before = pictures(max(cuts[-1], i - _LOOK_FRAMES), i).median(dim=0).values
    after = pictures(i, i + _LOOK_FRAMES).median(dim=0).values
    return float((after - before).abs().mean()) > threshold


def detect_cuts(signatures: torch.Tensor, threshold: float = CUT_THRESHOLD,
                ratio: float = CUT_RATIO) -> List[int]:
    """Indices of the first frame of each shot (always starts with 0).

    A cut is a change that is

    * large in absolute terms,
    * large compared with the motion just before it (a fast pan or a fade changes
      every frame a little and is not a cut),
    * and lasting: the picture after it stays different from the picture before it.
      A muzzle flash, a lightning strike or a strobe changes everything for a frame
      and then comes back; treating those as cuts would restart the stabilisation at
      every flash, which is exactly when it is needed.
    """
    count = signatures.shape[0]
    if count == 0:
        return []
    change = [0.0] + (signatures[1:] - signatures[:-1]).abs().mean(dim=1).tolist()
    cuts = [0]
    for i in range(1, count):
        if _is_cut(i, change, cuts, lambda a, b: signatures[a:b], threshold, ratio):
            cuts.append(i)
    return cuts


def _window_bounds(times: Sequence[float], half_width: float):
    """For each time, the index range [lo, hi) of the samples within +/- half_width."""
    los = [bisect_left(times, t - half_width) for t in times]
    his = [bisect_right(times, t + half_width) for t in times]
    return los, his


def _box_mean(values: torch.Tensor, present: torch.Tensor, los, his) -> torch.Tensor:
    """Mean over each window of the samples that exist. ``values`` is (N, ...) float64,
    ``present`` (N,) bool. A window that holds no sample takes the result of the nearest
    window that does, so the value arrives without a jump (the shot-wide mean used
    before made the picture step by a factor of 2.6 in one frame)."""
    shape = (-1,) + (1,) * (values.dim() - 1)
    mask = present.to(values.dtype).view(shape)
    zero = torch.zeros_like(values[:1])
    sums = torch.cat([zero, (values * mask).cumsum(dim=0)])
    counts = torch.cat([torch.zeros(1, dtype=values.dtype), present.to(values.dtype).cumsum(dim=0)])
    lo = torch.tensor(los)
    hi = torch.tensor(his)
    total = sums[hi] - sums[lo]
    n = (counts[hi] - counts[lo]).view(shape)
    out = total / n.clamp(min=1.0)
    return out[_nearest_filled((n.flatten() > 0).tolist())]


def _nearest_filled(filled) -> torch.Tensor:
    """For each position, the index of the nearest position that is filled (itself if it is)."""
    have = [i for i, ok in enumerate(filled) if ok]
    if not have:
        return torch.arange(len(filled))
    out = []
    for i in range(len(filled)):
        k = bisect_left(have, i)
        left = have[max(k - 1, 0)]
        right = have[min(k, len(have) - 1)]
        out.append(left if i - left <= right - i else right)
    return torch.tensor(out)


def _running_mean(samples: list, los, his) -> list:
    """Windowed mean for LARGE values (the neural grid is 24 576 numbers per frame): a
    running sum that adds and removes one frame at a time, so the memory used is the
    frames themselves, not several float64 copies of the whole sequence. Frames that did
    not record the key are skipped; an empty window takes the nearest result."""
    template = next(s for s in samples if s is not None)
    total = torch.zeros_like(template, dtype=torch.float64, device="cpu")
    count, lo, hi, out = 0, 0, 0, []
    for want_lo, want_hi in zip(los, his):
        while hi < want_hi:
            if samples[hi] is not None:
                total += samples[hi].detach().to("cpu", torch.float64)
                count += 1
            hi += 1
        while lo < want_lo:
            if samples[lo] is not None:
                total -= samples[lo].detach().to("cpu", torch.float64)
                count -= 1
            lo += 1
        out.append((total / count).to(template.device, template.dtype) if count else None)
    nearest = _nearest_filled([o is not None for o in out]).tolist()
    return [out[j] for j in nearest]


def _sliding_extreme(values: torch.Tensor, present: torch.Tensor, los, his, upper: bool) -> torch.Tensor:
    """Sliding maximum (or minimum) of the samples that exist, per window."""
    fill = float("-inf") if upper else float("inf")
    shape = (-1,) + (1,) * (values.dim() - 1)
    masked = torch.where(present.view(shape), values, torch.full_like(values, fill))
    reduce = torch.amax if upper else torch.amin
    overall = reduce(masked, dim=0)
    out = torch.empty_like(values)
    for i, (lo, hi) in enumerate(zip(los, his)):
        out[i] = reduce(masked[lo:hi], dim=0)
    empty = torch.isinf(out)
    return torch.where(empty, overall.expand_as(out), out)


def _stabilise_key(policy: str, samples: list, times: Sequence[float], window_s: float) -> list:
    """One key over one shot. ``samples`` holds a tensor/bool per frame, or None when the
    frame did not record the key. Returns one value per frame."""
    present = torch.tensor([s is not None for s in samples])
    template = next(s for s in samples if s is not None)

    if policy == "vote":
        votes = [bool(s) for s in samples if s is not None]
        yes = sum(votes)
        winner = yes * 2 > len(votes) or (yes * 2 == len(votes) and votes[0])
        return [winner] * len(samples)

    if policy == "level" and template.numel() > _LARGE_VALUE:
        los, his = _window_bounds(times, window_s)
        return _running_mean(samples, los, his)

    zero = torch.zeros_like(template, dtype=torch.float64, device="cpu")
    values = torch.stack([zero if s is None else s.detach().to("cpu", torch.float64) for s in samples])
    los, his = _window_bounds(times, window_s)
    if policy == "log_level":
        smooth = torch.exp(_box_mean(torch.log(values.clamp(min=_LOG_FLOOR)), present, los, his))
    elif policy == "level":
        smooth = _box_mean(values, present, los, his)
    elif policy in ("upper", "lower"):
        envelope = _sliding_extreme(values, present, los, his, upper=policy == "upper")
        # Averaging the envelope over half the window keeps it on the safe side of every
        # frame: each envelope value inside that half-window already covers the frame.
        inner_lo, inner_hi = _window_bounds(times, window_s / 2.0)
        smooth = _box_mean(envelope, torch.ones_like(present), inner_lo, inner_hi)
    else:
        raise ValueError(f"unknown policy '{policy}'")
    return [smooth[i].to(template.device, template.dtype) for i in range(len(samples))]


def stabilise(params: Sequence[RenderParams], times_s: Sequence[float], cuts: Sequence[int],
              window_s: float = 1.0) -> List[RenderParams]:
    """Per-frame recorded parameters -> frozen parameters that are steady inside each shot.

    ``times_s`` are the presentation times of the frames, ``cuts`` the index of the first
    frame of each shot (as :func:`detect_cuts` returns them). The inputs are not modified.
    """
    if len(params) != len(times_s):
        raise ValueError("one time per frame is required")
    if not params:
        return []
    methods = {p.method for p in params}
    if len(methods) != 1:
        raise ValueError(f"a video is rendered with one operator, got {sorted(methods)}")
    method = methods.pop()
    starts = sorted(set(cuts) | {0})
    if starts[-1] >= len(params) or starts[0] < 0:
        raise ValueError("cut index outside the video")

    out: List[Dict] = [dict() for _ in params]
    for start, end in zip(starts, starts[1:] + [len(params)]):
        shot = params[start:end]
        times = list(times_s[start:end])
        keys = []
        for p in shot:
            keys.extend(k for k in p.stats if k not in keys)
        for key in keys:
            policy = KEY_POLICY.get(key)
            if policy is None:
                raise KeyError(f"no temporal rule for render parameter '{key}': add it to KEY_POLICY")
            smoothed = _stabilise_key(policy, [p.stats.get(key) for p in shot], times, window_s)
            for offset, value in enumerate(smoothed):
                out[start + offset][key] = value
    return [RenderParams(method=method, stats=stats, frozen=True) for stats in out]


# ------------------------------------------------------------- while the frames come

class NeedsEveryFrame(Exception):
    """These measurements can only be smoothed once every frame has been measured."""


class _Rows:
    """Values of one shape in a row, numbered from 0, of which the first ones can be let go."""

    def __init__(self, like: torch.Tensor):
        self._data = torch.empty((512,) + tuple(like.shape), dtype=torch.float64)
        self._first = self._needed = self._count = 0        # the numbers of the first held, first needed, next one

    def append(self, value: torch.Tensor) -> None:
        if self._count - self._first == len(self._data):
            kept = self._data[self._needed - self._first:]
            data = torch.empty((max(512, 2 * len(kept)),) + tuple(kept.shape[1:]), dtype=torch.float64)
            data[:len(kept)] = kept
            self._data, self._first = data, self._needed
        self._data[self._count - self._first] = value
        self._count += 1

    def __getitem__(self, i: int) -> torch.Tensor:
        return self._data[(self._count + i if i < 0 else i) - self._first]

    def between(self, lo: int, hi: int) -> torch.Tensor:
        return self._data[lo - self._first:hi - self._first]

    def forget(self, before: int) -> None:
        self._needed = max(self._needed, before)


class _Value:
    """One recorded key over a shot in progress. It follows :func:`_stabilise_key` operation
    by operation: a sum of floating-point numbers depends on the order they are added in,
    so the sums run from the start of the shot here too."""

    def __init__(self, policy: str, first: torch.Tensor):
        self.policy, self.like = policy, first
        self.extreme = policy in ("upper", "lower")
        self.large = policy == "level" and first.numel() > _LARGE_VALUE
        if self.large:                                      # as _running_mean
            self.samples = []
            self.total = torch.zeros_like(first, dtype=torch.float64, device="cpu")
            self.lo = self.hi = 0
        else:                                               # as _box_mean
            zero = torch.zeros_like(first, dtype=torch.float64, device="cpu")
            self.values = _Rows(zero) if self.extreme else None
            self.sums = _Rows(zero)
            self.sums.append(zero)

    def add(self, sample: torch.Tensor) -> None:
        if self.large:
            self.samples.append(sample.detach())
            return
        value = sample.detach().to("cpu", torch.float64)
        if self.extreme:
            self.values.append(value)
        else:
            self._sum(torch.log(value.clamp(min=_LOG_FLOOR)) if self.policy == "log_level" else value)

    def _sum(self, value: torch.Tensor) -> None:
        self.sums.append(self.sums[-1] + value)

    def envelope(self, lo: int, hi: int) -> None:
        """The extreme of the next window, once its last sample is there."""
        if self.extreme:
            reduce = torch.amax if self.policy == "upper" else torch.amin
            found = reduce(self.values.between(lo, hi), dim=0)
            if torch.isinf(found).any():
                raise NeedsEveryFrame("an infinite value is replaced by the extreme of the whole shot")
            self._sum(found)

    def smooth(self, inner, outer) -> torch.Tensor:
        """The value of the next frame, given its half window and its window."""
        if self.large:
            while self.hi < outer[1]:
                self.total += self.samples[self.hi].to("cpu", torch.float64)
                self.hi += 1
            while self.lo < outer[0]:
                self.total -= self.samples[self.lo].to("cpu", torch.float64)
                self.samples[self.lo] = None
                self.lo += 1
            return (self.total / (self.hi - self.lo)).to(self.like.device, self.like.dtype)
        lo, hi = inner if self.extreme else outer
        mean = (self.sums[hi] - self.sums[lo]) / torch.tensor(float(hi - lo), dtype=torch.float64)
        if self.policy == "log_level":
            mean = torch.exp(mean)
        self.sums.forget(outer[0])
        if self.extreme:
            self.values.forget(outer[0])
        return mean.to(self.like.device, self.like.dtype)


class _Shot:
    """A shot in progress: its frames go in, their smoothed parameters come out in order."""

    def __init__(self, window_s: float):
        self.window_s = window_s
        self.times: List[float] = []
        self.values: Dict[str, _Value] = {}
        self.enveloped = self.settled = 0

    def _around(self, i: int, half_width: float):
        t = self.times[i]
        return bisect_left(self.times, t - half_width), bisect_right(self.times, t + half_width)

    def add(self, params: RenderParams, time_s: float) -> None:
        if not self.times:
            self.values = {key: _Value(KEY_POLICY[key], sample) for key, sample in params.stats.items()}
        for key, value in self.values.items():
            value.add(params.stats[key])
        self.times.append(time_s)

    def settle(self, method: str, ended: bool = False) -> List[RenderParams]:
        """The parameters no later frame can change any more: a window is complete once a
        frame past its end is there, or the shot has ended."""
        times, out = self.times, []
        last = times[-1]
        while self.enveloped < len(times) and (ended or times[self.enveloped] + self.window_s < last):
            window = self._around(self.enveloped, self.window_s)
            for value in self.values.values():
                value.envelope(*window)
            self.enveloped += 1
        while self.settled < len(times) and (ended or times[self.settled] + self.window_s < last):
            inner = self._around(self.settled, self.window_s / 2.0)
            if inner[1] > self.enveloped:
                break
            outer = self._around(self.settled, self.window_s)
            out.append(RenderParams(method=method, frozen=True, stats={
                key: value.smooth(inner, outer) for key, value in self.values.items()}))
            self.settled += 1
        return out


class WhileTheyCome:
    """:func:`detect_cuts` and :func:`stabilise` for frames that are still being measured.

    :meth:`add` takes one more frame and returns the parameters that settles: those of the
    frames a second and a half before it, that nothing to come can change (one and a half
    times ``window_s``, and the few frames that tell a cut from a flash). :meth:`close`
    returns the last ones. They are the bits the two functions give for the whole
    recording; :attr:`cuts` holds the shots found so far. ``len()``: the frames settled.

    Raises :class:`NeedsEveryFrame` for what cannot be known on the way: a vote is counted
    over the whole shot, a value some frames did not record comes from the nearest that did."""

    def __init__(self, window_s: float = 1.0):
        self.cuts: List[int] = []
        self._window_s = window_s
        self._method = self._keys = self._shot = self._last = None
        self._change = [0.0]
        self._thumbnails: list = []                 # let go (None) once no cut can depend on them
        self._undecided = deque()                   # frames of which it is not known yet whether they begin a shot
        self._settled = 0

    def __len__(self) -> int:
        return self._settled

    def _accept(self, params: RenderParams, time_s: float) -> None:
        if self._keys is None:
            self._method, self._keys = params.method, set(params.stats)
            for key in params.stats:
                if key not in KEY_POLICY:
                    raise KeyError(f"no temporal rule for render parameter '{key}': add it to KEY_POLICY")
                if KEY_POLICY[key] == "vote":
                    raise NeedsEveryFrame(f"'{key}' is voted over a whole shot")
        elif params.method != self._method:
            raise ValueError(f"a video is rendered with one operator, got {sorted({params.method, self._method})}")
        elif set(params.stats) != self._keys:
            raise NeedsEveryFrame("some values were not recorded by every frame")
        elif time_s < self._last:
            raise NeedsEveryFrame("the timestamps do not follow each other")
        self._last = time_s

    def add(self, params: RenderParams, time_s: float, signature: torch.Tensor) -> List[RenderParams]:
        self._accept(params, time_s)
        if self._thumbnails:
            self._change.append(float((signature - self._thumbnails[-1]).abs()[None].mean(dim=1)))
        self._thumbnails.append(signature)
        self._undecided.append((params, time_s))
        return self._advance(len(self._thumbnails) - _LOOK_FRAMES + 1)

    def close(self) -> List[RenderParams]:
        return self._advance(len(self._thumbnails), ended=True)

    def _advance(self, decidable: int, ended: bool = False) -> List[RenderParams]:
        out = []
        for i in range(len(self._thumbnails) - len(self._undecided), decidable):
            if i == 0 or _is_cut(i, self._change, self.cuts, lambda a, b: torch.stack(self._thumbnails[a:b]),
                                 CUT_THRESHOLD, CUT_RATIO):
                if self._shot is not None:
                    out += self._shot.settle(self._method, ended=True)
                self._shot = _Shot(self._window_s)
                self.cuts.append(i)
            self._shot.add(*self._undecided.popleft())
            if i >= _LOOK_FRAMES:
                self._thumbnails[i - _LOOK_FRAMES] = None
        if self._shot is not None:
            out += self._shot.settle(self._method, ended)
        self._settled += len(out)
        return out
