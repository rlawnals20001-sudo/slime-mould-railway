"""Beat the slime mould: a railway by simulated annealing.

    python entry.py city.json network.json

Start from the shortest tree that joins all the peaks, then try millions of small changes: nudge a node, bend or
straighten a line, lay or lift a link, grow or cut a branch, slide a junction, split or merge one. The cost is the
length of track, plus a price on every person short of the target, on trips that wind too much and on track whose
loss would strand a peak. Early on, worse changes are often taken; later hardly ever. All geometry is in km.

The recipe doesn't know how good the real railway is, so it aims at fixed targets that beat most of them (aims()).
They come from studying real railways with the kit's city.py; nothing about any place is stored here.
Two runs with fixed seeds, one a processor; the cheaper network wins. Steps are counted, not seconds.
"""
import json
import math
import multiprocessing as mp
import sys

import numpy as np
from numba import njit
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.spatial.distance import cdist

STEPS = 8_000_000            # per run
HOT, COLD = 1.0, 0.01        # km; the temperature falls evenly on a log scale
PRICE = np.array([3000.0, 1500.0, 1500.0, 0.03])   # km for: all people, 1.0 of detour, all track weak, 1 node
SEEDS = (1, 2)

R = 0.998            # a person counts as served within 1 km of track; stay a hair inside
MAXD = 10            # links per node at most
B0, NB = -33.0, 66   # 1 km bins that index the population cells


def index_cells(X):
    bx = np.clip((X[:, 0] - B0).astype(np.int64), 0, NB - 1)
    by = np.clip((X[:, 1] - B0).astype(np.int64), 0, NB - 1)
    k = by * NB + bx
    o = np.argsort(k, kind="stable")
    start = np.searchsorted(k[o], np.arange(NB * NB + 1))
    return X[o, 0].copy(), X[o, 1].copy(), (X[o, 2] / X[:, 2].sum()).copy(), start.astype(np.int64)


@njit
def _cover(ax, ay, bx, by, sign, cx, cy, cw, start, cnt):
    """Add (+1) or remove (-1) one straight link from the cover counts; return the change in served share."""
    if ay > by:
        ax, ay, bx, by = bx, by, ax, ay
    dx, dy = bx - ax, by - ay
    q = dx * dx + dy * dy
    r2, out = R * R, 0.0
    j0, j1 = max(0, int(ay - R - B0)), min(NB - 1, int(by + R - B0))
    for j in range(j0, j1 + 1):
        lo, hi = j + B0 - R, j + 1 + B0 + R
        t0 = 0.0 if dy < 1e-9 else max(0.0, (lo - ay) / dy)
        t1 = 1.0 if dy < 1e-9 else min(1.0, (hi - ay) / dy)
        if t1 < t0:
            continue
        xa, xb = ax + t0 * dx, ax + t1 * dx
        if xa > xb:
            xa, xb = xb, xa
        i0, i1 = max(0, int(xa - R - B0)), min(NB - 1, int(xb + R - B0))
        for c in range(start[j * NB + i0], start[j * NB + i1 + 1]):
            px, py = cx[c] - ax, cy[c] - ay
            t = 0.0 if q < 1e-12 else min(1.0, max(0.0, (px * dx + py * dy) / q))
            ex, ey = px - t * dx, py - t * dy
            if ex * ex + ey * ey <= r2:
                if sign > 0:
                    if cnt[c] == 0:
                        out += cw[c]
                    cnt[c] += 1
                else:
                    cnt[c] -= 1
                    if cnt[c] == 0:
                        out -= cw[c]
    return out


@njit
def _adjacent(a, b, adj, deg):
    for k in range(deg[a]):
        if adj[a, k] == b:
            return True
    return False


@njit
def _link(a, b, eb, ew, X, adj, deg, EB, EW, S, cx, cy, cw, start, cnt):
    i, j = deg[a], deg[b]
    adj[a, i] = b; EB[a, i] = eb; EW[a, i] = ew; deg[a] += 1
    adj[b, j] = a; EB[b, j] = eb; EW[b, j] = ew; deg[b] += 1
    d = math.hypot(X[a, 0] - X[b, 0], X[a, 1] - X[b, 1])
    S[0] += d; S[2] += eb * d; S[3] += ew * d
    S[1] += _cover(X[a, 0], X[a, 1], X[b, 0], X[b, 1], 1, cx, cy, cw, start, cnt)


@njit
def _unlink(a, b, X, adj, deg, EB, EW, S, cx, cy, cw, start, cnt):
    eb = ew = 0.0
    for u, v in ((a, b), (b, a)):
        for k in range(deg[u]):
            if adj[u, k] == v:
                eb, ew = EB[u, k], EW[u, k]
                deg[u] -= 1; z = deg[u]
                adj[u, k] = adj[u, z]; EB[u, k] = EB[u, z]; EW[u, k] = EW[u, z]
                break
    d = math.hypot(X[a, 0] - X[b, 0], X[a, 1] - X[b, 1])
    S[0] -= d; S[2] -= eb * d; S[3] -= ew * d
    S[1] += _cover(X[a, 0], X[a, 1], X[b, 0], X[b, 1], -1, cx, cy, cw, start, cnt)
    return eb, ew


@njit
def _full(n, X, adj, deg, np_, wp, inv, ci, cf, hid, hubs, xs, wi, wf):
    """Exact trips and weak links. Fills, for every chain of track between hubs, how much trip length runs over
    it (cf[:,1]) and how much its loss matters (cf[:,2]). Returns (sum of detours, weak km, chains), or -1."""
    ed, dead = wi[0], wi[1]
    sp = 0; st = wi[2]; live = n
    for u in range(n):
        ed[u] = deg[u]; dead[u] = 0
        if u >= np_ and deg[u] == 0:                                # just removed
            dead[u] = 1; live -= 1
        elif u >= np_ and deg[u] == 1:
            st[sp] = u; sp += 1
    while sp > 0:                                                   # plain dead ends carry no trips
        sp -= 1; u = st[sp]
        if dead[u]: continue
        if ed[u] == 0: return -1.0, 0.0, 0                          # a loose piece
        dead[u] = 1; live -= 1
        for k in range(deg[u]):
            v = adj[u, k]
            if not dead[v]:
                ed[v] -= 1
                if v >= np_ and ed[v] <= 1:
                    st[sp] = v; sp += 1
    h = 0
    for u in range(n):
        hid[u] = -1
        if u < np_ or (not dead[u] and ed[u] > 2):
            hid[u] = h; hubs[h] = u; h += 1
    m = 0; inner = 0                                                # ci: to, from, mate, first, last
    for i in range(h):
        u = hubs[i]; xs[i] = m
        for k in range(deg[u]):
            c = adj[u, k]
            if dead[c]: continue
            p = u; f = c
            d = math.hypot(X[p, 0] - X[c, 0], X[p, 1] - X[c, 1])
            while hid[c] < 0:
                nx = -1; inner += 1
                for q in range(deg[c]):
                    if adj[c, q] != p and not dead[adj[c, q]]:
                        nx = adj[c, q]; break
                p, c = c, nx
                d += math.hypot(X[p, 0] - X[c, 0], X[p, 1] - X[c, 1])
            if c == u: continue
            ci[m, 0] = hid[c]; ci[m, 1] = i; ci[m, 2] = -1; ci[m, 3] = f; ci[m, 4] = p
            cf[m, 0] = d; cf[m, 1] = 0.0; cf[m, 2] = 0.0; m += 1
    xs[h] = m
    if 2 * (live - h) != inner: return -1.0, 0.0, 0                 # a loose loop
    for e in range(m):
        if ci[e, 2] >= 0: continue
        a, b = ci[e, 1], ci[e, 0]
        for g in range(xs[b], xs[b + 1]):
            if ci[g, 0] == a and ci[g, 2] < 0 and g != e and ci[g, 3] == (ci[e, 4] if ci[e, 4] != hubs[a] else hubs[a]) \
                    and ci[e, 3] == (ci[g, 4] if ci[g, 4] != hubs[b] else hubs[b]):
                ci[e, 2] = g; ci[g, 2] = e; break
    num, low, par, it = wi[3], wi[4], wi[5], wi[6]; keep = wf[0]
    tot = 1.0
    for i in range(h):
        num[i] = -1; par[i] = -1; it[i] = xs[i]
        keep[i] = 1.0 - wp[i] if i < np_ else 1.0
        tot *= keep[i]
    st[0] = 0; sp = 1; num[0] = 0; low[0] = 0; t = 1; weak = 0.0
    while sp > 0:
        u = st[sp - 1]
        if it[u] < xs[u + 1]:
            e = it[u]; it[u] += 1; v = ci[e, 0]
            if num[v] < 0:
                num[v] = t; low[v] = t; t += 1; par[v] = e; st[sp] = v; sp += 1
            elif par[u] < 0 or e != ci[par[u], 2]:
                if num[v] < low[u]: low[u] = num[v]
        else:
            sp -= 1; e = par[u]
            if e >= 0:
                p = ci[e, 1]
                if low[u] < low[p]: low[p] = low[u]
                if low[u] > num[p]:
                    w = (1.0 - keep[u]) * (1.0 - min(1.0, tot / max(keep[u], 1e-12)))
                    w = max(w, 1e-9)
                    cf[e, 2] = w; cf[ci[e, 2], 2] = w; weak += w * cf[e, 0]
                keep[p] *= keep[u]
    for i in range(h):
        if num[i] < 0:
            return -1.0, 0.0, 0
    # shortest trips from every peak, with a heap
    s = 0.0; dist, key, acc = wf[1], wf[2], wf[3]; hp, pe, order = wi[7], wi[8], wi[9]
    for a in range(np_ - 1):
        for i in range(h):
            dist[i] = 1e18; pe[i] = -1; acc[i] = 0.0
        dist[a] = 0.0; key[0] = 0.0; hp[0] = a; z = 1; left = np_ - 1 - a; oc = 0
        while z > 0 and left > 0:
            d, u = key[0], hp[0]; z -= 1
            if z > 0:                                               # sift the last one down
                kx, hx = key[z], hp[z]; i = 0
                while True:
                    c = 2 * i + 1
                    if c >= z: break
                    if c + 1 < z and key[c + 1] < key[c]: c += 1
                    if key[c] >= kx: break
                    key[i] = key[c]; hp[i] = hp[c]; i = c
                key[i] = kx; hp[i] = hx
            if d > dist[u]: continue
            order[oc] = u; oc += 1
            if a < u < np_:
                s += d * inv[a, u]; acc[u] += inv[a, u]; left -= 1
            for e in range(xs[u], xs[u + 1]):
                v = ci[e, 0]; nd = d + cf[e, 0]
                if nd < dist[v]:
                    dist[v] = nd; pe[v] = e
                    i = z; z += 1
                    while i > 0:
                        q = (i - 1) >> 1
                        if key[q] <= nd: break
                        key[i] = key[q]; hp[i] = hp[q]; i = q
                    key[i] = nd; hp[i] = v
        for i in range(oc - 1, 0, -1):
            u = order[i]
            if acc[u] > 0.0:
                e = pe[u]; cf[e, 1] += acc[u]; acc[ci[e, 1]] += acc[u]
    for e in range(m):
        g = ci[e, 2]
        if g > e:
            b = cf[e, 1] + cf[g, 1]; cf[e, 1] = b; cf[g, 1] = b
    return s, weak, m


@njit
def _spread(n, m, adj, deg, EB, EW, ci, cf, hid, hubs, dead):
    """Write what each chain carries onto its links."""
    for u in range(n):
        for k in range(deg[u]):
            EB[u, k] = 0.0; EW[u, k] = 0.0
    for e in range(m):
        p, c = hubs[ci[e, 1]], ci[e, 3]; b, w = cf[e, 1], cf[e, 2]
        while True:
            for k in range(deg[p]):
                if adj[p, k] == c:
                    EB[p, k] = b; EW[p, k] = w; break
            if hid[c] >= 0: break
            nx = -1
            for q in range(deg[c]):
                if adj[c, q] != p and not dead[adj[c, q]]:
                    nx = adj[c, q]; break
            p, c = c, nx


@njit
def anneal(P, wp, X0, E0, cx, cy, cw, start, steps, T0, T1, seed, need, trip, weakest, lam):
    """P peaks; wp chance that each counts; X0/E0 first network (peaks first). Returns the best network found."""
    np.random.seed(seed)
    np_, CAP = len(P), 1200
    X = np.zeros((CAP, 2)); adj = np.zeros((CAP, MAXD + 1), np.int64); deg = np.zeros(CAP, np.int64)
    cnt = np.zeros(len(cx), np.int64); S = np.zeros(4)      # km, share served, sum of detours, weak km
    EB = np.zeros((CAP, MAXD + 1)); EW = np.zeros((CAP, MAXD + 1)); opv = np.zeros((64, 2))
    ci = np.zeros((CAP * 4, 5), np.int64); cf = np.zeros((CAP * 4, 3)); hid = np.zeros(CAP, np.int64); hubs = np.zeros(CAP, np.int64)
    xs = np.zeros(CAP + 1, np.int64); wi = np.zeros((10, CAP * 8), np.int64); wf = np.zeros((4, CAP * 8))
    n = len(X0); X[:n] = X0
    for k in range(len(E0)):
        _link(E0[k, 0], E0[k, 1], 0.0, 0.0, X, adj, deg, EB, EW, S, cx, cy, cw, start, cnt)
    inv = np.zeros((np_, np_)); W = 0.0
    for i in range(np_):
        for j in range(i + 1, np_):
            w = wp[i] * wp[j]; W += w
            inv[i, j] = w / math.hypot(P[i, 0] - P[j, 0], P[i, 1] - P[j, 1])
    sd, wk, m = _full(n, X, adj, deg, np_, wp, inv, ci, cf, hid, hubs, xs, wi, wf)
    _spread(n, m, adj, deg, EB, EW, ci, cf, hid, hubs, wi[1]); S[2] = sd; S[3] = wk; stale = 0
    cost = S[0] + lam[3] * n + lam[0] * max(0.0, need - S[1]) + lam[1] * max(0.0, S[2] / W - trip) + lam[2] * max(0.0, S[3] / S[0] - weakest)
    best = 1e18; bX = X[:n].copy(); bA = adj[:n].copy(); bD = deg[:n].copy()
    op = np.zeros((64, 3), np.int64); old = np.zeros((4, 3))
    for s in range(steps):
        T = T0 * (T1 / T0) ** (s / steps)
        n0 = n; no = 0; kill = -1; topo = False
        # --- propose: a list of links to cut and lay, and at most one moved, new or removed node
        r = np.random.random()
        if r < 0.42:                                               # nudge a node
            mv = 0
            if n == np_: continue
            a = np.random.randint(np_, n)
            sg = 0.03 * 40.0 ** np.random.random()
            nxp = X[a, 0] + sg * np.random.randn(); nyp = X[a, 1] + sg * np.random.randn()
            if abs(nxp) > 30 or abs(nyp) > 30: continue
            da = deg[a]
            for k in range(da - 1, -1, -1):
                op[no, 0] = 0; op[no, 1] = a; op[no, 2] = adj[a, k]; no += 1
            m = no
            op[no, 0] = 2; op[no, 1] = a; no += 1; old[0, 0] = nxp; old[0, 1] = nyp
            for k in range(m):
                op[no, 0] = 1; op[no, 1] = a; op[no, 2] = op[k, 2]; no += 1
        elif r < 0.52:                                             # bend a link: put a node in it
            mv = 1
            if n >= CAP - 2: continue
            a = np.random.randint(0, n)
            if deg[a] == 0: continue
            b = adj[a, np.random.randint(0, deg[a])]
            f = np.random.random(); o = 0.7 * np.random.randn(); L = math.hypot(X[b, 0] - X[a, 0], X[b, 1] - X[a, 1])
            if L < 0.3: continue
            ux, uy = (X[b, 0] - X[a, 0]) / L, (X[b, 1] - X[a, 1]) / L
            X[n, 0] = min(30.0, max(-30.0, X[a, 0] + f * L * ux - o * uy)); X[n, 1] = min(30.0, max(-30.0, X[a, 1] + f * L * uy + o * ux))
            deg[n] = 0
            op[0] = (0, a, b); op[1] = (1, a, n); op[2] = (1, n, b); no = 3; n += 1
        elif r < 0.62:                                             # straighten: take a plain node out
            mv = 2
            if n == np_: continue
            c = np.random.randint(np_, n)
            if deg[c] != 2: continue
            a, b = adj[c, 0], adj[c, 1]
            op[0] = (0, c, a); op[1] = (0, c, b); no = 2
            if not _adjacent(a, b, adj, deg):
                op[2] = (1, a, b); no = 3
            else: topo = True
            kill = c
        elif r < 0.68:                                             # drop a link, or a dead end
            mv = 3
            a = np.random.randint(0, n)
            if deg[a] == 0: continue
            k = np.random.randint(0, deg[a]); b = adj[a, k]
            if EW[a, k] > 0.0: continue
            op[0] = (0, a, b); no = 1; topo = True
            if a >= np_ and deg[a] == 1 or b >= np_ and deg[b] == 1: topo = False
            if a >= np_ and deg[a] == 1: kill = a
            elif b >= np_ and deg[b] == 1: kill = b
        elif r < 0.75:                                             # join 2 nodes
            mv = 4; topo = True
            a = np.random.randint(0, n); rad = 1.0 + 5.0 * np.random.random() ** 2; c = 0; b = -1
            for i in range(n):
                if i != a and abs(X[i, 0] - X[a, 0]) < rad and abs(X[i, 1] - X[a, 1]) < rad:
                    c += 1
                    if np.random.random() * c < 1.0: b = i
            if b < 0 or _adjacent(a, b, adj, deg) or deg[a] >= MAXD - 1 or deg[b] >= MAXD - 1: continue
            op[0] = (1, a, b); no = 1
        elif r < 0.81:                                             # grow a dead end
            mv = 5
            if n >= CAP - 2: continue
            a = np.random.randint(0, n)
            if deg[a] >= MAXD - 1: continue
            g = 2 * math.pi * np.random.random(); L = 0.5 + 2.0 * np.random.random()
            X[n, 0] = min(30.0, max(-30.0, X[a, 0] + L * math.cos(g))); X[n, 1] = min(30.0, max(-30.0, X[a, 1] + L * math.sin(g))); deg[n] = 0
            op[0] = (1, a, n); no = 1; n += 1
        elif r < 0.90:                                             # slide one end of a link to a neighbour
            mv = 6; topo = True
            a = np.random.randint(0, n)
            if deg[a] == 0: continue
            b = adj[a, np.random.randint(0, deg[a])]
            if deg[b] < 2: continue
            c = adj[b, np.random.randint(0, deg[b])]
            if c == a or _adjacent(a, c, adj, deg) or deg[c] >= MAXD - 1: continue
            op[0] = (0, a, b); op[1] = (1, a, c); no = 2
            if b >= np_ and deg[b] == 2 and np.random.random() < 0.3 and deg[c] >= 2:
                op[2] = (0, b, c); no = 3; kill = b
        elif r < 0.95:                                             # branch: 2 links of a node leave together
            mv = 7; topo = True
            if n >= CAP - 2: continue
            a = np.random.randint(0, n)
            if deg[a] < 2: continue
            i = np.random.randint(0, deg[a]); j = np.random.randint(0, deg[a])
            if i == j: continue
            b, c = adj[a, i], adj[a, j]; u, v, w = np.random.random(), np.random.random(), np.random.random(); q = u + v + w
            X[n, 0] = (u * X[a, 0] + v * X[b, 0] + w * X[c, 0]) / q; X[n, 1] = (u * X[a, 1] + v * X[b, 1] + w * X[c, 1]) / q; deg[n] = 0
            op[0] = (0, a, b); op[1] = (0, a, c); op[2] = (1, a, n); op[3] = (1, n, b); op[4] = (1, n, c); no = 5; n += 1
        else:                                                      # melt a plain node into a neighbour
            mv = 8; topo = True
            if n == np_: continue
            c = np.random.randint(np_, n)
            if deg[c] < 2: continue
            a = adj[c, np.random.randint(0, deg[c])]
            if deg[a] + deg[c] > MAXD - 1: continue
            for k in range(deg[c]):
                op[no] = (0, c, adj[c, k]); no += 1
            m = no
            for k in range(m):
                b = op[k, 2]
                if b != a and not _adjacent(a, b, adj, deg):
                    op[no] = (1, a, b); no += 1
            kill = c
        # --- do it
        L0, c0, s0, w0 = S[0], S[1], S[2], S[3]; eb = ew = 0.0
        for k in range(no):
            o = op[k, 0]
            if o == 0:
                e1, e2 = _unlink(op[k, 1], op[k, 2], X, adj, deg, EB, EW, S, cx, cy, cw, start, cnt)
                opv[k, 0] = e1; opv[k, 1] = e2; eb = e1; ew = e2
            elif o == 1:
                if mv == 0: eb = opv[k - no // 2 - 1, 0]; ew = opv[k - no // 2 - 1, 1]
                elif mv == 5 or topo: eb = 0.0; ew = 0.0
                _link(op[k, 1], op[k, 2], eb, ew, X, adj, deg, EB, EW, S, cx, cy, cw, start, cnt)
            else:
                a = op[k, 1]; x, y = X[a, 0], X[a, 1]
                X[a, 0], X[a, 1] = old[0, 0], old[0, 1]; old[0, 0], old[0, 1] = x, y
        # --- judge: the cheap half first; trips and weak links are recounted only when the shape of the network changes
        limit = cost - T * math.log(1.0 - np.random.random())
        new = S[0] + lam[3] * (n - (kill >= 0)) + lam[0] * max(0.0, need - S[1])
        if not topo:
            new += lam[1] * max(0.0, S[2] / W - trip) + lam[2] * max(0.0, S[3] / S[0] - weakest)
        good = new <= limit
        if good and (topo or stale > 300):
            sd, wk, m = _full(n, X, adj, deg, np_, wp, inv, ci, cf, hid, hubs, xs, wi, wf)
            if sd < 0:
                good = False
            else:
                if topo: new += lam[1] * max(0.0, sd / W - trip) + lam[2] * max(0.0, wk / S[0] - weakest)
                good = new <= limit
                if good:
                    _spread(n, m, adj, deg, EB, EW, ci, cf, hid, hubs, wi[1]); S[2] = sd; S[3] = wk; stale = 0
                    new = S[0] + lam[3] * (n - (kill >= 0)) + lam[0] * max(0.0, need - S[1]) + lam[1] * max(0.0, sd / W - trip) + lam[2] * max(0.0, wk / S[0] - weakest)
        if good:
            cost = new; stale += 1
            if kill >= 0:                                          # the last node takes the removed node's number
                z = n - 1
                if kill != z:
                    X[kill] = X[z]; deg[kill] = deg[z]
                    for k in range(deg[z]):
                        b = adj[z, k]; adj[kill, k] = b; EB[kill, k] = EB[z, k]; EW[kill, k] = EW[z, k]
                        for i in range(deg[b]):
                            if adj[b, i] == z: adj[b, i] = kill
                n -= 1
            if cost < best - 1e-9 and s > steps * 0.6:
                best = cost; bX = X[:n].copy(); bA = adj[:n].copy(); bD = deg[:n].copy()
        else:
            for k in range(no - 1, -1, -1):
                o = op[k, 0]
                if o == 1: _unlink(op[k, 1], op[k, 2], X, adj, deg, EB, EW, S, cx, cy, cw, start, cnt)
                elif o == 0: _link(op[k, 1], op[k, 2], opv[k, 0], opv[k, 1], X, adj, deg, EB, EW, S, cx, cy, cw, start, cnt)
                else:
                    a = op[k, 1]; x, y = X[a, 0], X[a, 1]
                    X[a, 0], X[a, 1] = old[0, 0], old[0, 1]; old[0, 0], old[0, 1] = x, y
            S[0], S[1], S[2], S[3] = L0, c0, s0, w0
            n = n0
    return bX, bA, bD, best


def aims(X, P):
    """Share of people to reach, longest mean detour, largest weak share.

    Some real railways reach far more people than usual. In the 41 I looked at, that happened mostly in 2 kinds of
    city, so the aim is higher there: compact ones where the crowds aren't only at the peaks (half the people within
    12.5 km of the centre, under a fifth of them within 1 km of a peak), and the very largest. Not all of those need
    it, but missing one costs the most, because their real railways are so long."""
    w = X[:, 2] / X[:, 2].sum()
    d = np.hypot(X[:, 0], X[:, 1]); o = np.argsort(d, kind="stable")
    half = d[o][np.searchsorted(np.cumsum(w[o]), 0.5)]
    crowd = w[(cdist(P, X[:, :2]) < 1).any(0)].sum()
    if half < 12.5 and crowd < 0.2 or X[:, 2].sum() > 12e6:
        return 0.745, 1.395, 0.03
    return 0.632, 1.46, 0.075


def grow(job):
    X, P, steps, seed = job
    M = minimum_spanning_tree(cdist(P, P)).tocoo()
    E = np.c_[M.row, M.col].astype(np.int64)
    return anneal(P, np.ones(len(P)), P.copy(), E, *index_cells(X), steps, HOT, COLD, seed, *aims(X, P), PRICE)


def send(put, job):
    put.send(grow(job))
    put.close()


def main(src, dst):
    city = json.load(open(src))
    X, P = np.array(city["people"], float), np.array(city["peaks"], float)
    grow((X, P, 100, 0))                                            # compiles once; forked runs share the result
    jobs, runs = [], []
    for s in SEEDS:                                                 # plain pipes: nothing is written to disk
        get, put = mp.Pipe(False)
        mp.Process(target=send, args=(put, (X, P, STEPS, s))).start(); put.close(); jobs.append(get)
    for get in jobs:
        try:
            runs.append(get.recv())
        except (EOFError, OSError):                                 # that run died; the other one still counts
            pass
    nodes, adj, deg, _ = min(runs, key=lambda r: r[3])
    links = [[a, int(b)] for a in range(len(nodes)) for b in adj[a, :deg[a]] if a < b]
    json.dump({"nodes": nodes.tolist(), "links": links, "peaks": list(range(len(P)))}, open(dst, "w"))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
