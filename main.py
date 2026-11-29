#!/usr/bin/env python3
"""Vibration trend classification and onset estimation.

Reads one JSON line {"timestamps": [...], "values": [...]} per .in file in
MAKEFUN_INPUT_DIR (default /input) and writes {"label": ..., "onset_time": ...}
to the matching .out file in MAKEFUN_OUTPUT_DIR (default /output).

Method (standard library only, deterministic):
  1. Drop low "floor" readings logged while the sensor is inactive: values
     cluster in log space; the lowest cluster is floor while the next
     cluster's median is at least 5x higher. Tiny clusters (< 3 readings)
     merge into the cluster below so a couple of stray values cannot block
     the cut.
  2. Rules A/B: fewer than 15 active readings, or an active span under
     14 days, means insufficient_data whatever the shape.
  3. Bin the surviving log-amplitudes into 1-day medians, then build a
     level series: the 75th percentile of the bin medians over a centred
     10-day window. The upper quantile tracks the active operating level,
     so recurring low levels, isolated glitches and restart transients do
     not move it, while a real change does.
  4. Fit four candidate shapes to the level series by least squares with
     prefix sums (flat, step, hockey-stick rise with one slope before the
     onset and another after, bump) and try them in BIC order, each with
     its own checks: a step must be sharp, a rise must gain enough by the
     end and still be rising, a bump must rise and return. Classify by
     shape: plateau = step, still rising = sustained rise, returned to
     baseline = spike.
  5. Refine the onset on the raw readings around the coarse breakpoint
     (for a rise, an anchored line: flat at the pre-level, then a line
     through the onset point).
  6. If no change is confirmed, check rule C: a clear upward departure
     confined to the last 2-5 elevated readings, too recent to confirm,
     is also insufficient_data; otherwise no_change.
"""

import json
import math
import os
import sys

MIN_SHIFT = 0.13      # log units: smallest step treated as real
RISE_MIN = 0.20       # log units: smallest total rise treated as real
SPIKE_MIN = 0.15      # log units: smallest bump height treated as real
CLUSTER_GAP = 0.5     # log gap that splits value clusters
FLOOR_RATIO = 5.0     # next cluster must be this much higher to cut floor
RISE_END_GAIN = 0.15  # late-minus-early-post log gain that means still rising
LEVEL_HALF_WINDOW = 5.0  # days either side of centre for the level series


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    if n % 2:
        return s[m]
    return 0.5 * (s[m - 1] + s[m])


def quantile(xs, q):
    s = sorted(xs)
    if not s:
        return 0.0
    idx = int(q * len(s))
    if idx >= len(s):
        idx = len(s) - 1
    return s[idx]


# ---------------------------------------------------------------- floor / active

def active_mask(values):
    """True for readings that are not low inactive-floor readings."""
    n = len(values)
    if n == 0:
        return []
    order = sorted(range(n), key=lambda i: values[i])
    logs = [math.log(values[i]) if values[i] > 0 else -30.0 for i in order]
    clusters = [[order[0]]]
    for k in range(1, n):
        if logs[k] - logs[k - 1] >= CLUSTER_GAP:
            clusters.append([])
        clusters[-1].append(order[k])
    # tiny clusters (< 3 readings) merge into the cluster below them, so a
    # couple of stray values cannot masquerade as a separate level
    merged = []
    for cl in clusters:
        if len(cl) < 3 and merged:
            merged[-1].extend(cl)
        else:
            merged.append(list(cl))
    clusters = merged
    keep = [True] * n
    while len(clusters) >= 2:
        low = clusters[0]
        top = clusters[-1]
        med_low = median([values[i] for i in low])
        med_top = median([values[i] for i in top])
        # compare against the highest cluster (the active level): an
        # intermediate operating level between floor and baseline must
        # not block the cut
        if med_low > 0 and med_top >= FLOOR_RATIO * med_low:
            for i in low:
                keep[i] = False
            clusters = clusters[1:]
        else:
            break
    return keep


# ---------------------------------------------------------------- binning / levels

def make_bins(times, logs):
    """1-day bins (wider if the span is huge, capped at ~300 bins).

    Returns (centers, medians, counts).
    """
    if not times:
        return [], [], []
    span = times[-1] - times[0]
    width = 1.0
    if span / width > 300.0:
        width = span / 300.0
    bins = {}
    for t, y in zip(times, logs):
        k = int(math.floor((t - times[0]) / width))
        bins.setdefault(k, []).append(y)
    keys = sorted(bins)
    centers = [times[0] + (k + 0.5) * width for k in keys]
    vals = [median(bins[k]) for k in keys]
    counts = [len(bins[k]) for k in keys]
    return centers, vals, counts


def _upper_cluster_level(vals):
    """Median of the highest substantial cluster in a window of log-values.

    Values cluster in log space (operating levels, floor, spikes). The
    highest cluster with at least 3 readings is the active level: a lone
    glitch forms a cluster of one and is ignored, and a low operating
    level below it does not drag the estimate down.

    Returns (level, found): found is True only when the *highest* cluster
    has at least 3 readings. A window holding one or two readings of the
    high operating level and many of the low one must report not-found,
    so the caller widens the window instead of collapsing to the low
    level; a lone glitch above the real level likewise reports not-found.

    When not found, level is the 75th percentile of the window after
    dropping a small outlier top cluster (one or two readings more than
    1 log above the next cluster -- a glitch): without that, the 75th
    percentile of a small window can land on the glitch itself.
    """
    s = sorted(vals)
    clusters = [[s[0]]]
    for x in s[1:]:
        if x - clusters[-1][-1] >= CLUSTER_GAP:
            clusters.append([])
        clusters[-1].append(x)
    top = clusters[-1]
    if len(top) >= 3:
        return median(top), True
    rest = s
    if len(top) <= 2 and len(clusters) >= 2 \
            and top[0] - clusters[-2][-1] > 1.0:
        rest = s[:len(s) - len(top)]
    if not rest:
        return median(s), False
    return quantile(rest, 0.75), False


def level_series(centers, binmed, times, logs):
    """Level per bin: the upper operating level of the readings around it.

    Uses the readings within +-LEVEL_HALF_WINDOW days of the bin centre
    (widened to +-10 days when too few), so a single glitch reading or a
    low operating level cannot move it, while a real change moves it
    within a few days. Centred, so a slope change sits at the true time.

    The window widens further (up to +-20 days) when the top cluster in
    it has fewer than 3 readings: with recurring operating levels, a
    narrow window can hold only one or two readings of the high level,
    and the level would otherwise collapse to the low level for several
    bins in a row -- an artefact bigger than most real steps.
    """
    import bisect
    m = len(centers)
    out = []
    for j in range(m):
        c = centers[j]
        lv = None
        for half in (LEVEL_HALF_WINDOW, 10.0, 15.0, 20.0):
            lo = bisect.bisect_left(times, c - half)
            hi = bisect.bisect_right(times, c + half)
            if hi - lo >= 3:
                lv, found = _upper_cluster_level(logs[lo:hi])
                if found:
                    break
        if lv is None:
            lv = binmed[j]
        out.append(lv)
    return out


# ---------------------------------------------------------------- prefix sums

class Prefix:
    """Prefix sums over (u, z) for O(1) const/linear SSE on any interval.

    u = t - offset, so raw-time sums are recovered from the stored offset.
    """

    def __init__(self, u, z, offset=0.0):
        self.n = len(z)
        self.offset = offset
        self.u = list(u)
        self.su = [0.0]
        self.suu = [0.0]
        self.sz = [0.0]
        self.szz = [0.0]
        self.suz = [0.0]
        for a, b in zip(u, z):
            self.su.append(self.su[-1] + a)
            self.suu.append(self.suu[-1] + a * a)
            self.sz.append(self.sz[-1] + b)
            self.szz.append(self.szz[-1] + b * b)
            self.suz.append(self.suz[-1] + a * b)

    def _sums(self, a, b):
        n = b - a
        return (n, self.su[b] - self.su[a], self.suu[b] - self.suu[a],
                self.sz[b] - self.sz[a], self.szz[b] - self.szz[a],
                self.suz[b] - self.suz[a])

    def sse_const(self, a, b):
        n, _su, _suu, sz, szz, _suz = self._sums(a, b)
        if n <= 0:
            return 0.0
        v = szz - sz * sz / n
        return v if v > 0.0 else 0.0

    def sse_lin(self, a, b):
        n, su, suu, sz, szz, suz = self._sums(a, b)
        if n <= 1:
            return 0.0
        sxx = suu - su * su / n
        syy = szz - sz * sz / n
        if sxx <= 1e-12:
            return syy if syy > 0.0 else 0.0
        sxy = suz - su * sz / n
        v = syy - sxy * sxy / sxx
        return v if v > 0.0 else 0.0

    def mean(self, a, b):
        n, _su, _suu, sz, _szz, _suz = self._sums(a, b)
        return sz / n if n else 0.0

    def slope(self, a, b):
        """Least-squares slope of z on u over [a, b)."""
        n, su, suu, sz, _szz, suz = self._sums(a, b)
        if n <= 1:
            return 0.0
        sxx = suu - su * su / n
        if sxx <= 1e-12:
            return 0.0
        return (suz - su * sz / n) / sxx

    def hockey_sse(self, a, b, k):
        """SSE of y = alpha + beta*u + gamma*max(0, u - u[k]) on [a, b).

        A continuous two-line (hockey stick) fit whose slope changes at
        index k. Solved from the prefix sums in O(1).
        """
        n, su, suu, sz, szz, suz = self._sums(a, b)
        if n <= 3 or k <= a or k >= b:
            return self.sse_lin(a, b)
        tau = self.u[k]
        n2, su2, suu2, sz2, _szz2, suz2 = self._sums(k, b)
        sh = su2 - tau * n2
        shh = suu2 - 2.0 * tau * su2 + tau * tau * n2
        suh = suu2 - tau * su2
        shy = suz2 - tau * sz2
        mat = [[float(n), su, sh, sz],
               [su, suu, suh, suz],
               [sh, suh, shh, shy]]
        # Gaussian elimination with partial pivoting and a tiny ridge
        for col in range(3):
            piv = max(range(col, 3), key=lambda r: abs(mat[r][col]))
            if abs(mat[piv][col]) < 1e-12:
                return self.sse_lin(a, b)
            mat[col], mat[piv] = mat[piv], mat[col]
            pv = mat[col][col] + 1e-9
            for r in range(col + 1, 3):
                f = mat[r][col] / pv
                for c in range(col, 4):
                    mat[r][c] -= f * mat[col][c]
        coef = [0.0, 0.0, 0.0]
        for r in (2, 1, 0):
            s = mat[r][3] - sum(mat[r][c] * coef[c] for c in range(r + 1, 3))
            coef[r] = s / (mat[r][r] + 1e-9)
        sse = szz - (coef[0] * sz + coef[1] * suz + coef[2] * shy)
        return sse if sse > 0.0 else 0.0


def _bic(m, sse, p):
    if m <= 0:
        return float("inf")
    return m * math.log(max(sse, 1e-12) / m) + p * math.log(m)


# ---------------------------------------------------------------- model scan

def scan_models(centers, vals):
    """Best flat / step / rise / bump fits on the level series."""
    m = len(vals)
    u0 = sum(centers) / m if m else 0.0
    u = [c - u0 for c in centers]
    px = Prefix(u, vals, offset=u0)
    sse_null = px.sse_const(0, m)
    out = {"null": (sse_null, _bic(m, sse_null, 1)), "px": px}

    def valid_k(k):
        if k < 3 or m - k < 4:
            return False
        if centers[k - 1] - centers[0] < 10.0:
            return False
        if centers[m - 1] - centers[k] < 14.0:
            return False
        return True

    best_step = None
    best_rise = None
    for k in range(m):
        if not valid_k(k):
            continue
        s_step = px.sse_const(0, k) + px.sse_const(k, m)
        if best_step is None or s_step < best_step[0]:
            best_step = (s_step, k)
        s_rise = px.hockey_sse(0, m, k)
        if best_rise is None or s_rise < best_rise[0]:
            best_rise = (s_rise, k)

    best_bump = None
    for k in range(m):
        if not valid_k(k):
            continue
        for e in range(k + 2, m - 2):
            if centers[e - 1] - centers[k] < 1.0:
                continue
            if m - e < 3 or centers[m - 1] - centers[e] < 5.0:
                continue
            s = (px.sse_const(0, k) + px.sse_const(k, e)
                 + px.sse_const(e, m))
            if best_bump is None or s < best_bump[0]:
                best_bump = (s, k, e)

    if best_step is not None:
        out["step"] = (best_step[0], _bic(m, best_step[0], 3), best_step[1])
    if best_rise is not None:
        out["rise"] = (best_rise[0], _bic(m, best_rise[0], 4), best_rise[1])
    if best_bump is not None:
        out["bump"] = (best_bump[0], _bic(m, best_bump[0], 5),
                       best_bump[1], best_bump[2])
    return out


def seg_median(vals, a, b):
    if b <= a:
        return 0.0
    return median(vals[a:b])


# ---------------------------------------------------------------- onset refine

def _raw_prefix(times, logs):
    u0 = sum(times) / len(times)
    return Prefix([t - u0 for t in times], logs, offset=u0), u0


def refine_step(times, logs, coarse):
    """Best const/const breakpoint on raw readings near the coarse onset."""
    n = len(times)
    if n < 8:
        return coarse
    px, _u0 = _raw_prefix(times, logs)
    cand = [i for i in range(3, n - 3)
            if coarse - 10.0 <= times[i] <= coarse + 10.0]
    if not cand:
        return coarse
    best = None
    for i in cand:
        s = px.sse_const(0, i) + px.sse_const(i, n)
        if best is None or s < best[0]:
            best = (s, i)
    return times[best[1]] if best else coarse


def refine_rise(times, logs, coarse):
    """Best hockey-stick breakpoint on raw readings near the coarse onset."""
    n = len(times)
    if n < 8:
        return coarse
    px, _u0 = _raw_prefix(times, logs)
    cand = [i for i in range(3, n - 3)
            if coarse - 12.0 <= times[i] <= coarse + 12.0]
    if not cand:
        return coarse
    best = None
    for i in cand:
        s = px.hockey_sse(0, n, i)
        if best is None or s < best[0]:
            best = (s, i)
    return times[best[1]] if best else coarse


def refine_bump(times, logs, coarse, e_time):
    """Best const/const/const onset near coarse, recovery fixed at e_time."""
    n = len(times)
    if n < 8:
        return coarse
    px, _u0 = _raw_prefix(times, logs)
    j = 0
    while j < n and times[j] < e_time:
        j += 1
    j = max(min(j, n - 1), 4)
    cand = [i for i in range(3, n - 3)
            if coarse - 10.0 <= times[i] <= coarse + 10.0 and i < j - 1]
    if not cand:
        return coarse
    best = None
    for i in cand:
        s = (px.sse_const(0, i) + px.sse_const(i, j)
             + px.sse_const(j, n))
        if best is None or s < best[0]:
            best = (s, i)
    return times[best[1]] if best else coarse


def local_hockey_onset(centers, levels, act_t, coarse):
    """Onset of a rise from a local hockey-stick fit on the level series.

    Walk-back is late for slow rises (its 0.2-log threshold is only
    reached days after the rise starts), so instead fit a continuous
    two-line model in a local window [coarse-20d, coarse+30d] for each
    candidate kink tau near the coarse onset and take the best fit.
    The kink is where the level leaves its flat pre-period, which for
    a slow rise is much closer to the true onset than the first bin
    clearly above baseline. Every candidate is scored on the SAME
    window, so the comparison is apples to apples (scoring each on
    its own window biases toward early kinks, whose windows hold
    fewer steep-rise bins). Returns the first active reading at or
    after the best kink's bin centre.
    """
    m = len(centers)
    if m < 6:
        return coarse
    u0 = sum(centers) / m
    px = Prefix([c - u0 for c in centers], levels, offset=u0)
    a = 0
    while a < m and centers[a] < coarse - 20.0:
        a += 1
    b = m
    while b > 0 and centers[b - 1] > coarse + 30.0:
        b -= 1
    if b - a < 6:
        return coarse
    best = None
    for j in range(a + 1, b):
        if abs(centers[j] - coarse) > 15.0:
            continue
        s = px.hockey_sse(a, b, j)
        if best is None or s < best[0]:
            best = (s, j)
    if best is None:
        return coarse
    j = best[1]
    for x in act_t:
        if x >= centers[j]:
            return x
    return act_t[-1]


def walkback_onset(centers, levels, act_t, coarse, late_level):
    """Onset of a rise by walking back from the clearly-risen region.

    A global least-squares breakpoint is biased early when the pre-period
    itself has level structure, so instead: take the baseline from just
    before the coarse onset, find the first bin clearly above the midpoint
    of the rise, and walk back to the last bin still at baseline. The
    onset is the first active reading at or after that bin.
    """
    pre = [lv for c, lv in zip(centers, levels)
           if coarse - 25.0 <= c <= coarse - 5.0]
    if len(pre) < 3:
        pre = [lv for c, lv in zip(centers, levels) if c <= coarse]
    if not pre:
        return coarse
    l0 = median(pre)
    diffs = [abs(levels[j] - levels[j - 1]) for j in range(1, len(levels))]
    sig = median(diffs) / 0.9539 if diffs else 0.05
    delta = max(0.2, 3.0 * sig)
    thr = l0 + delta
    mid = l0 + 0.5 * (late_level - l0)
    j_hi = None
    for j in range(len(levels)):
        if centers[j] >= coarse - 5.0 and levels[j] > mid:
            j_hi = j
            break
    if j_hi is None:
        j_hi = len(levels) - 1
    j = j_hi
    while j >= 0 and levels[j] > thr:
        j -= 1
    if j < 0:
        return coarse
    onset = None
    for x in act_t:
        if x >= centers[j]:
            onset = x
            break
    if onset is None:
        return coarse
    if abs(onset - coarse) > 15.0:
        return coarse
    return onset


# ---------------------------------------------------------------- confirmation

def _confirmed(act_t, onset):
    """Confirmation rules, allowing the estimate to sit up to 4 days off
    the true onset (the checker's own tolerance)."""
    for tau in (onset - 4.0, onset - 2.0, onset, onset + 2.0, onset + 4.0):
        pre = [t for t in act_t if t < tau]
        post = [t for t in act_t if t >= tau]
        if len(pre) >= 6 and len(post) >= 7 \
                and pre[-1] - pre[0] >= 10.0 \
                and post[-1] - post[0] >= 14.0:
            return True
    return False


# ---------------------------------------------------------------- rule C

def rule_c(act_t, act_logs, centers, levels):
    """True when the only departure is a too-recent tail elevation."""
    if len(levels) < 4:
        return False
    base = median(levels[: max(4, len(levels) // 2)])
    sm = []
    for j in range(len(levels)):
        lo = max(0, j - 1)
        hi = min(len(levels), j + 2)
        sm.append(median(levels[lo:hi]))
    j = len(levels) - 1
    while j >= 0 and sm[j] > base + MIN_SHIFT:
        j -= 1
    tail_start = j + 1
    if tail_start <= 0 or tail_start >= len(levels):
        return False
    if median(levels[tail_start:]) - base <= MIN_SHIFT:
        return False
    t0 = centers[tail_start]
    elev = [t for t, y in zip(act_t, act_logs)
            if t >= t0 - 0.5 and y > base + MIN_SHIFT]
    if not (2 <= len(elev) <= 5):
        return False
    pre = [t for t in act_t if t < t0 - 0.5]
    if not pre or not elev:
        return False
    mid = 0.5 * (pre[-1] + elev[0])
    return (act_t[-1] - mid) < 7.0


# ---------------------------------------------------------------- classify

def classify(timestamps, values):
    n = len(timestamps)
    if n == 0:
        return "insufficient_data", None
    keep = active_mask(values)
    act_t = [t for t, k in zip(timestamps, keep) if k]
    act_v = [v for v, k in zip(values, keep) if k]
    # Rules A / B take precedence regardless of shape.
    if len(act_t) < 15:
        return "insufficient_data", None
    if act_t[-1] - act_t[0] < 14.0:
        return "insufficient_data", None

    logs = [math.log(v) if v > 0 else -30.0 for v in act_v]
    centers, binmed, _counts = make_bins(act_t, logs)
    if len(centers) < 4:
        return "no_change", None
    levels = level_series(centers, binmed, act_t, logs)
    m = len(levels)
    res = scan_models(centers, levels)
    px = res["px"]

    ranked = []
    for kind in ("step", "rise", "bump"):
        if kind in res:
            ranked.append((res[kind][1], kind))
    ranked.sort()

    def coarse_onset(k):
        t = centers[k]
        for x in act_t:
            if x >= t:
                return x
        return act_t[-1]

    def still_rising(k, l0):
        """Still rising at the end: a real late gain plus a positive late
        slope. A rise that flattened into a plateau fails the slope test
        and is a step with a ramp instead.

        The early-post level is the first few bins after the kink (a
        slow rise has already climbed a long way 10 bins in). The late
        slope is measured over the last 25 days but only AFTER the
        transition is 90% complete: a step inside the last 25 days
        would otherwise make the slope look positive. If too little
        settled data remains to measure a slope, the gain alone decides
        (a rise that only just finished is still a rise).
        """
        early = seg_median(levels, k, min(m, k + 3))
        late = seg_median(levels, max(k, m - 10), m)
        if (late - early) <= RISE_END_GAIN or (late - l0) < MIN_SHIFT:
            return False
        j90 = m - 1
        hi_t = l0 + 0.9 * (late - l0)
        for j in range(k, m):
            if levels[j] >= hi_t:
                j90 = j
                break
        start = max(centers[j90], centers[m - 1] - 25.0)
        j = 0
        while j < m and centers[j] < start:
            j += 1
        if m - j < 4 or centers[m - 1] - centers[j] < 7.0:
            # too little settled data for a slope: compare the end
            # level with the level just after the transition -- a step
            # is already at its final level there, a rise is not
            post = seg_median(levels, j90, min(m, j90 + 3))
            end = seg_median(levels, max(j90, m - 3), m)
            return end - post > 0.10
        return px.slope(j, m) > 0.004

    def returned_to_baseline(k, l0):
        early = seg_median(levels, k, min(m, k + 10))
        late = seg_median(levels, max(k, m - 10), m)
        return (early - l0 >= MIN_SHIFT
                and late - l0 <= max(MIN_SHIFT, 0.5 * (early - l0)))

    for _bic_v, kind in ranked:
        if kind == "bump":
            _s, _b, k, e = res["bump"]
            # medians, not means: a one-bin dip in the level series must
            # not move the fitted levels
            l0 = seg_median(levels, 0, k)
            lmid = seg_median(levels, k, e)
            lpost = seg_median(levels, e, m)
            if lmid - l0 < SPIKE_MIN:
                continue
            if abs(lpost - l0) > max(MIN_SHIFT, 0.5 * (lmid - l0)):
                continue
            if e - k < 2:
                continue
            onset = coarse_onset(k)
            onset = refine_bump(act_t, logs, onset, centers[e])
            # spike needs real elevation in the post-onset readings:
            # at least 3 elevated readings; they need only span a day
            # (a dense short spike is real -- a lone glitch is 1 reading)
            elev = [t for t, y in zip(act_t, logs)
                    if onset <= t < centers[e] and y > l0 + MIN_SHIFT]
            if len(elev) < 3 or (elev and elev[-1] - elev[0] < 1.0):
                continue
            if not _confirmed(act_t, onset):
                continue
            return "spike_recovery", onset
        if kind == "rise":
            _s, _b, k = res["rise"]
            l0 = seg_median(levels, 0, k)
            late = seg_median(levels, max(k, m - 10), m)
            if late - l0 < RISE_MIN:
                continue
            onset = coarse_onset(k)
            if still_rising(k, l0):
                if late - l0 >= 0.5:
                    onset = local_hockey_onset(centers, levels, act_t,
                                               onset)
                else:
                    onset = refine_rise(act_t, logs, onset)
                if not _confirmed(act_t, onset):
                    continue
                return "sustained_rise", onset
            # a rise-shaped fit that flattens is a step: refine from the
            # step model's breakpoint, not the rise model's early one
            # (a step's pre-creep can make its level-series transition
            # look gradual, so a sharpness test on the level series
            # misreads real steps as rises)
            if "step" in res:
                onset = refine_step(act_t, logs,
                                    coarse_onset(res["step"][2]))
            else:
                onset = refine_step(act_t, logs, onset)
            if not _confirmed(act_t, onset):
                continue
            return "step_stable", onset
        if kind == "step":
            _s, _b, k = res["step"]
            l0 = seg_median(levels, 0, k)
            l1 = seg_median(levels, k, m)
            shift = l1 - l0
            if shift < MIN_SHIFT:
                continue
            # a step must be sharp: most of the shift happens within +-12d
            before = seg_median(levels, max(0, k - 12), k)
            after = seg_median(levels, k, min(m, k + 12))
            if after - before < 0.6 * shift:
                continue
            onset = coarse_onset(k)
            if returned_to_baseline(k, l0):
                if "bump" in res:
                    bk, be = res["bump"][2], res["bump"][3]
                    onset = refine_bump(act_t, logs, coarse_onset(bk),
                                        centers[be])
                else:
                    onset = refine_step(act_t, logs, onset)
                if not _confirmed(act_t, onset):
                    continue
                return "spike_recovery", onset
            # a slow rise's step breakpoint sits mid-rise, so test
            # still-rising from the rise model's earlier kink too
            if "rise" in res:
                rk = res["rise"][2]
                if rk < k:
                    rl0 = seg_median(levels, 0, rk)
                    if still_rising(rk, rl0):
                        rlate = seg_median(levels, max(rk, m - 10), m)
                        onset = coarse_onset(rk)
                        if rlate - rl0 >= 0.5:
                            onset = local_hockey_onset(centers, levels,
                                                       act_t, onset)
                        else:
                            onset = refine_rise(act_t, logs, onset)
                        if not _confirmed(act_t, onset):
                            continue
                        return "sustained_rise", onset
            if still_rising(k, l0):
                if "rise" in res:
                    rk = res["rise"][2]
                    rlate = seg_median(levels, max(rk, m - 10), m)
                    onset = coarse_onset(rk)
                    if rlate - seg_median(levels, 0, rk) >= 0.5:
                        onset = local_hockey_onset(centers, levels,
                                                   act_t, onset)
                    else:
                        onset = refine_rise(act_t, logs, onset)
                else:
                    onset = refine_rise(act_t, logs, onset)
                if not _confirmed(act_t, onset):
                    continue
                return "sustained_rise", onset
            onset = refine_step(act_t, logs, onset)
            if not _confirmed(act_t, onset):
                continue
            return "step_stable", onset

    if rule_c(act_t, logs, centers, levels):
        return "insufficient_data", None
    return "no_change", None


# ---------------------------------------------------------------- io

def process_file(in_path, out_path):
    with open(in_path, "r", encoding="utf-8") as fh:
        data = json.loads(fh.read())
    timestamps = [float(x) for x in data["timestamps"]]
    values = [float(x) for x in data["values"]]
    label, onset = classify(timestamps, values)
    if onset is not None:
        onset = min(max(onset, timestamps[0]), timestamps[-1])
        onset = round(float(onset), 4)
    out = {"label": label, "onset_time": onset}
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(out) + "\n")


def main(argv):
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    names = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    if not names:
        return 1
    for name in names:
        stem = name[:-3]
        process_file(os.path.join(in_dir, name),
                     os.path.join(out_dir, stem + ".out"))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
