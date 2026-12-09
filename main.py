"""Exact 0/1 knapsack solver.

Reads the single input file in /input, solves every case exactly, and
writes one optimal total value per line to /output.

Method per case: all-fit shortcut; meet-in-the-middle via per-half
Pareto frontiers for n <= 34; otherwise SWAR packed-field dynamic
programming over capacities or values (grouped by weight or value
when duplicates dominate), with an LP-bound core reduction fallback
for shapes where packed DP would be too wide.
"""

import os
from array import array
from bisect import bisect_right
from itertools import accumulate


_cap_cache = {}


def _cap_consts(W, B):
    key = (W, B)
    c = _cap_cache.get(key)
    if c is None:
        F = (1 << B) - 1
        ONES = ((1 << ((W + 1) * B)) - 1) // F
        FULL = ONES * F
        HALL = ONES << (B - 1)
        c = (F, ONES, FULL, HALL, {})
        _cap_cache[key] = c
    return c


def swar_cap_ungrouped(items, W, total_v):
    B = 32 if total_v < (1 << 31) else 64
    tc = 'I' if B == 32 else 'Q'
    F, ONES, FULL, HALL, masks = _cap_consts(W, B)
    k = B - 1
    X = 0
    last_w = -1
    s = 0
    mk = FULL
    for w, v in items:
        if w != last_w:
            last_w = w
            s = w * B
            mk = masks.get(w)
            if mk is None:
                mk = FULL ^ ((1 << s) - 1)
                masks[w] = mk
        C = ((X << s) + v * ONES) & mk
        d = (X | HALL) - C
        m = d & HALL
        m -= m >> k
        X = C ^ ((X ^ C) & m)
    a = array(tc)
    a.frombytes(X.to_bytes((B // 8) * (W + 1), 'little'))
    return max(a)


def swar_cap_grouped(groups, W, total_v):
    B = 32 if total_v < (1 << 31) else 64
    tc = 'I' if B == 32 else 'Q'
    F, ONES, FULL, HALL, masks = _cap_consts(W, B)
    k = B - 1
    X = 0
    for w, pref in groups:
        kmax = W // w
        if kmax > len(pref) - 1:
            kmax = len(pref) - 1
        X0 = X
        for kk in range(1, kmax + 1):
            s = kk * w
            C = ((X0 << (s * B)) + pref[kk] * ONES) & FULL
            mk = masks.get(s)
            if mk is None:
                mk = FULL ^ ((1 << (s * B)) - 1)
                masks[s] = mk
            C &= mk
            d = (X | HALL) - C
            m = d & HALL
            m -= m >> k
            X = C ^ ((X ^ C) & m)
    a = array(tc)
    a.frombytes(X.to_bytes((B // 8) * (W + 1), 'little'))
    return max(a)


def swar_val_ungrouped(items, W, total_v):
    V = total_v
    B = 64
    F = (1 << B) - 1
    ONES = ((1 << ((V + 1) * B)) - 1) // F
    FULL = ONES * F
    HALL = ONES << (B - 1)
    k = B - 1
    X = (W + 1) * ONES & ~F
    last_v = -1
    s = 0
    for w, v in items:
        if v != last_v:
            last_v = v
            s = v * B
        C = (X << s) + w * ONES
        d = (X | HALL) - C
        m = d & HALL
        m -= m >> k
        X = X ^ ((X ^ C) & m)
    X &= FULL
    a = array('Q')
    a.frombytes(X.to_bytes(8 * (V + 1), 'little'))
    for i in range(V, -1, -1):
        if a[i] <= W:
            return i
    return 0


def swar_val_grouped(groups, W, total_v):
    V = total_v
    B = 64
    F = (1 << B) - 1
    ONES = ((1 << ((V + 1) * B)) - 1) // F
    FULL = ONES * F
    HALL = ONES << (B - 1)
    k = B - 1
    X = (W + 1) * ONES & ~F
    for v, pref in groups:
        kmax = V // v
        if kmax > len(pref) - 1:
            kmax = len(pref) - 1
        X0 = X
        for kk in range(1, kmax + 1):
            C = (X0 << (kk * v * B)) + pref[kk] * ONES
            d = (X | HALL) - C
            m = d & HALL
            m -= m >> k
            X = X ^ ((X ^ C) & m)
    X &= FULL
    a = array('Q')
    a.frombytes(X.to_bytes(8 * (V + 1), 'little'))
    for i in range(V, -1, -1):
        if a[i] <= W:
            return i
    return 0


def frontier(items, W):
    ws = [0]
    vs = [0]
    for w, v in items:
        sw = [x + w for x in ws]
        sv = [x + v for x in vs]
        nw = []
        nv = []
        i = j = 0
        la, lb = len(ws), len(sw)
        best = -1
        while i < la or j < lb:
            if j >= lb or (i < la and ws[i] <= sw[j]):
                cw, cv = ws[i], vs[i]
                i += 1
            else:
                cw, cv = sw[j], sv[j]
                j += 1
            if cw > W:
                continue
            if cv > best:
                if nw and nw[-1] == cw:
                    nv[-1] = cv
                else:
                    nw.append(cw)
                    nv.append(cv)
                best = cv
        ws, vs = nw, nv
        if len(ws) > 30000:
            return None
    return ws, vs


def halves_pareto(items, W):
    h = len(items) // 2
    f1 = frontier(items[:h], W)
    if f1 is None:
        return None
    f2 = frontier(items[h:], W)
    if f2 is None:
        return None
    ws1, vs1 = f1
    ws2, vs2 = f2
    if len(ws1) > len(ws2):
        ws1, vs1, ws2, vs2 = ws2, vs2, ws1, vs1
    best = 0
    br = bisect_right
    for w1, v1 in zip(ws1, vs1):
        idx = br(ws2, W - w1) - 1
        tot = v1 + vs2[idx]
        if tot > best:
            best = tot
    return best


def mitm(items, W):
    h = len(items) // 2
    left = items[:h]
    right = items[h:]
    sums2 = [0]
    for w, v in right:
        sums2 += [x + ((w << 64) | v) for x in sums2]
    sums2 = [x for x in sums2 if (x >> 64) <= W]
    sums2.sort()
    pruned = []
    best_v = -1
    for x in sums2:
        v = x & ((1 << 64) - 1)
        if v > best_v:
            pruned.append(x)
            best_v = v
    sums1 = [0]
    for w, v in left:
        sums1 += [x + ((w << 64) | v) for x in sums1]
    sums1 = [x for x in sums1 if (x >> 64) <= W]
    sums1.sort(reverse=True)
    best = 0
    j = 0
    lp = len(pruned)
    for x in sums1:
        w1 = x >> 64
        v1 = x & ((1 << 64) - 1)
        rem = W - w1
        while j < lp and (pruned[j] >> 64) <= rem:
            j += 1
        tot = v1 + (pruned[j - 1] & ((1 << 64) - 1))
        if tot > best:
            best = tot
    return best


def pareto(items, W, abort_above):
    ws = [0]
    vs = [0]
    for w, v in items:
        sw = [x + w for x in ws]
        sv = [x + v for x in vs]
        nw = []
        nv = []
        i = j = 0
        la, lb = len(ws), len(sw)
        best = -1
        while i < la or j < lb:
            if j >= lb or (i < la and ws[i] <= sw[j]):
                cw, cv = ws[i], vs[i]
                i += 1
            else:
                cw, cv = sw[j], sv[j]
                j += 1
            if cw > W:
                continue
            if cv > best:
                if nw and nw[-1] == cw:
                    nv[-1] = cv
                else:
                    nw.append(cw)
                    nv.append(cv)
                best = cv
        ws, vs = nw, nv
        if len(ws) > abort_above:
            return None
    return vs[-1]


def core_reduce(items, W):
    # Fix items that every optimal solution agrees on, using fractional
    # (LP) bounds in efficiency order. With s the LP break item, removing
    # an item before s refills from s onward, forcing in an item after s
    # refills from the start, and the other two bounds equal the LP bound.
    it = sorted((x for x in items if x[0] <= W), key=lambda x: x[1] / x[0], reverse=True)
    n = len(it)
    if n == 0:
        return 0, [], W
    swapped = True
    while swapped:
        swapped = False
        for i in range(n - 1):
            if it[i][1] * it[i + 1][0] < it[i + 1][1] * it[i][0]:
                it[i], it[i + 1] = it[i + 1], it[i]
                swapped = True
    ws = [x[0] for x in it]; vs = [x[1] for x in it]
    pw = list(accumulate(ws, initial=0)); pv = list(accumulate(vs, initial=0))
    br = bisect_right
    s = br(pw, W) - 1
    if s >= n:
        return sum(vs), [], W - pw[n]
    rem_s = W - pw[s]
    Ub, Un, Ud = pv[s], rem_s * vs[s], ws[s]
    cap = W; L = 0; S = set()
    for i in range(n):
        if ws[i] <= cap:
            cap -= ws[i]; L += vs[i]; S.add(i)
    cap = W; val = 0; taken = set()
    for i in range(n):
        if i == s: continue
        if ws[i] <= cap:
            cap -= ws[i]; val += vs[i]; taken.add(i)
    if val > L: L, S = val, taken
    mv = max(vs); mi = vs.index(mv)
    if mv > L: L, S = mv, {mi}
    core = []; base_v = 0; base_w = 0
    pws = pw[s]; pvs = pv[s]
    for i in range(n):
        if i < s:
            C = rem_s + ws[i]
            k = br(pw, pws + C) - 1
            bo = pv[k] - vs[i]
            no = (C - (pw[k] - pws)) * vs[k] if k < n else 0
            do = ws[k] if k < n else 1
            bi, ni, di = Ub, Un, Ud
        elif i > s:
            bo, no, do = Ub, Un, Ud
            capi = W - ws[i]
            k = br(pw, capi) - 1
            bi = vs[i] + pv[k]
            ni = (capi - pw[k]) * vs[k] if k < n else 0
            di = ws[k] if k < n else 1
        else:
            k = br(pw, pw[s + 1] + rem_s) - 1
            bo = pvs + pv[k] - pv[s + 1]
            no = (rem_s - (pw[k] - pw[s + 1])) * vs[k] if k < n else 0
            do = ws[k] if k < n else 1
            capi = W - ws[s]
            k = br(pw, capi) - 1
            bi = vs[s] + pv[k]
            ni = (capi - pw[k]) * vs[k] if k < n else 0
            di = ws[k] if k < n else 1
        if no < (L - bo) * do or (no <= (L - bo) * do and i in S):
            base_v += vs[i]; base_w += ws[i]
        elif ni < (L - bi) * di or (ni <= (L - bi) * di and i not in S):
            pass
        else:
            core.append(it[i])
    return base_v, core, W - base_w

def solve_core_fallback(items, W):
    base_v = 0
    for _pass in range(3):
        bv, core, W2 = core_reduce(items, W)
        base_v += bv
        shrunk = len(core) != len(items)
        items, W = core, W2
        if not items:
            return base_v
        if sum(w for w, _ in items) <= W:
            return base_v + sum(v for _, v in items)
        if not shrunk or len(items) <= 34:
            break
    if len(items) <= 34:
        r = halves_pareto(items, W)
        if r is not None:
            return base_v + r
        return base_v + mitm(items, W)
    r = pareto(items, W, abort_above=2000)
    if r is not None:
        return base_v + r
    total_v = sum(v for _, v in items)
    items = sorted(items)
    return base_v + swar_cap_ungrouped(items, W, total_v)


def solve_case(items, W):
    if not items:
        return 0
    total_w = sum(w for w, _ in items)
    total_v = sum(v for _, v in items)
    if total_w <= W:
        return total_v
    n = len(items)
    if n <= 34:
        r = halves_pareto(items, W)
        if r is not None:
            return r
        return mitm(items, W)
    B = 32 if total_v < (1 << 31) else 64
    cap_digits = (W + 1) * B // 30 + 1
    val_digits = (total_v + 1) * 64 // 30 + 1
    if cap_digits > 500000 and val_digits > 500000:
        return solve_core_fallback(items, W)
    cap_ops = n * 12 + n * cap_digits // 500
    val_ops = n * 12 + n * val_digits // 500
    cap_grouped = None
    ws_set = set(w for w, _ in items)
    if n > 3 * len(ws_set):
        lst = [(w, -v) for w, v in items]
        lst.sort()
        groups = []
        steps = 0
        i = 0
        while i < n:
            w = lst[i][0]
            j = i
            vals = []
            while j < n and lst[j][0] == w:
                vals.append(-lst[j][1])
                j += 1
            groups.append((w, list(accumulate(vals, initial=0))))
            kk = W // w
            steps += kk if kk < len(vals) else len(vals)
            i = j
        g_ops = steps * 12 + steps * cap_digits // 500 + len(groups) * 20
        if g_ops < cap_ops:
            cap_ops = g_ops
            cap_grouped = groups
    val_grouped = None
    vs_set = set(v for _, v in items)
    if n > 3 * len(vs_set):
        lst = [(v, w) for w, v in items]
        lst.sort()
        groups = []
        steps = 0
        i = 0
        while i < n:
            v = lst[i][0]
            j = i
            ws_ = []
            while j < n and lst[j][0] == v:
                ws_.append(lst[j][1])
                j += 1
            groups.append((v, list(accumulate(ws_, initial=0))))
            kk = total_v // v
            steps += kk if kk < len(ws_) else len(ws_)
            i = j
        g_ops = steps * 12 + steps * val_digits // 500 + len(groups) * 20
        if g_ops < val_ops:
            val_ops = g_ops
            val_grouped = groups
    if cap_ops <= val_ops:
        if cap_grouped is not None:
            return swar_cap_grouped(cap_grouped, W, total_v)
        items = sorted(items)
        return swar_cap_ungrouped(items, W, total_v)
    if val_grouped is not None:
        return swar_val_grouped(val_grouped, W, total_v)
    items = sorted(items, key=lambda x: x[1])
    return swar_val_ungrouped(items, W, total_v)


def main():
    names = [f for f in os.listdir('/input') if f.endswith('.in')]
    name = names[0]
    with open('/input/' + name, 'rb') as fh:
        data = fh.read()
    nums = list(map(int, data.split()))
    pos = 0
    T = nums[pos]
    pos += 1
    answers = []
    for _ in range(T):
        N = nums[pos]
        W = nums[pos + 1]
        pos += 2
        seg = nums[pos:pos + 2 * N]
        pos += 2 * N
        items = [(w, v) for w, v in zip(seg[0::2], seg[1::2]) if w <= W and v > 0]
        answers.append(str(solve_case(items, W)))
    out = '/output/' + name[:-3] + '.out'
    with open(out, 'w') as fh:
        fh.write('\n'.join(answers) + '\n')


if __name__ == '__main__':
    main()
