"""Two independent realizations of Brownian passage in a strip, in CPU FP64.

X and Y are independent standard Brownian motions. X starts at p, Y at 0.
The first exit of X from (0, 1) absorbs the path. The channel is Y>eta
at the first sampled upcrossing of c. The Euler layer observes grid times only.
"""
import math
import numpy as np
from numba import njit


@njit(cache=True)
def transverse_increment(a, b, rng):
    # Harmonic measure on the upper side of a strip, conditional on that exit.
    if a == b:
        return 0.0
    t = math.pi * a / (2.0*b)
    u = rng.random()
    # atanh(tan((2u-1)t)/tan(t)) as a log sine ratio avoids cancellation
    # for two nearly equal levels. Open interval excludes log of zero.
    while u == 0.0:
        u = rng.random()
    return b/math.pi * (math.log(math.sin(2*u*t)) - math.log(math.sin(2*(1-u)*t)))


@njit(cache=True)
def level_run(n, p, c, eta, marks, motion):
    last = np.full(n, p)
    y = np.zeros(n)
    depth = 0.0
    length = -math.log(p)
    kills = 0
    draws = 0
    while True:
        depth += marks.exponential(1.0/n)
        if depth >= length:
            break
        parent = marks.integers(0,n)
        victim = marks.integers(0,n-1)
        if victim >= parent:
            victim += 1
        dest = min(p*math.exp(depth), c)
        if last[parent] < dest:
            y[parent] += transverse_increment(last[parent], dest, motion)
            last[parent] = dest
            draws += 1
        last[victim] = last[parent]
        y[victim] = y[parent]
        kills += 1
    for i in range(n):
        if last[i] < c:
            y[i] += transverse_increment(last[i], c, motion)
            draws += 1
    w = (y > 0.0).sum()/n
    rare = (y > eta).sum()/n
    phat = math.exp(kills*math.log1p(-1/n))
    return phat, w, kills, draws, 0, 0, rare, 0.0


@njit(cache=True)
def extend_records(xs, ys, length, dt_sqrt, lon, lat):
    # Keep strict running records. Lower-boundary absorption adds no record.
    # Every record includes the physical Y at that time, including overshoot.
    x = xs[length-1]
    y = ys[length-1]
    count = 0
    while 0.0 < x < 1.0:
        x += dt_sqrt * lon.standard_normal()
        y += dt_sqrt * lat.standard_normal()
        count += 1
        if x > xs[length-1]:
            if length == len(xs):
                xs = np.concatenate((xs, np.empty(length)))
                ys = np.concatenate((ys, np.empty(length)))
            xs[length] = x
            ys[length] = y
            length += 1
    return xs[:length].copy(), ys[:length].copy(), count


@njit(cache=True)
def grid_run(n, p, c, eta, dt, selection, lon, lat):
    step = math.sqrt(dt)
    steps = 0
    largest_restart_overshoot = 0.0
    xs_list = []
    ys_list = []
    maxima = np.empty(n)
    for i in range(n):
        xs = np.empty(16)
        ys = np.empty(16)
        xs[0],ys[0] = p,0.0
        xs,ys,k = extend_records(xs,ys,1,step,lon,lon)
        steps += k
        xs_list.append(xs)
        ys_list.append(ys)
        maxima[i] = xs[-1]
    mass, kills, tie_rounds = 1.0, 0, 0
    while np.min(maxima) < 1.0:
        height = np.min(maxima)
        victims = np.flatnonzero(maxima == height)
        donors = np.flatnonzero(maxima > height)
        m = len(victims)
        kills += m
        if m > 1:
            tie_rounds += 1
        if m == n:
            return 0.0, np.nan, kills, steps, tie_rounds, 1, np.nan, largest_restart_overshoot
        mass *= (n-m)/n
        for victim in victims:
            donor = donors[selection.integers(0,len(donors))]
            records = xs_list[donor]
            keep = np.searchsorted(records, height, side="right") + 1
            largest_restart_overshoot = max(largest_restart_overshoot,records[keep-1]-height)
            xs = np.empty(keep+16)
            ys = np.empty(keep+16)
            xs[:keep] = records[:keep]
            ys[:keep] = ys_list[donor][:keep]
            xs,ys,k = extend_records(xs,ys,keep,step,lon,lon)
            steps += k
            xs_list[victim] = xs
            ys_list[victim] = ys
            maxima[victim] = xs[-1]
    positive = 0
    rare = 0
    for i in range(n):
        idx = np.searchsorted(xs_list[i],c)
        positive += ys_list[i][idx] > 0.
        rare += ys_list[i][idx] > eta
    return mass, positive/n, kills, steps, tie_rounds, 0, rare/n, largest_restart_overshoot


def simulate(layer, n, p, c, eta, dt, seed):
    setting, lon, lat = [np.random.default_rng(u) for u in np.random.SeedSequence(seed).spawn(3)]
    if layer == "level":
        return level_run(n,p,c,eta,setting,lon)
    if layer == "grid":
        return grid_run(n,p,c,eta,dt,setting,lon,lat)
    raise ValueError(layer)
