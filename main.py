"""Exact 0/1 knapsack solver.

Reads the single input file in /input, solves every case exactly, and
writes one optimal total value per line to /output.

Method per case: all-fit shortcut; SWAR packed-field DP for tiny
cases; meet-in-the-middle via packed-integer Pareto frontiers for
n <= 34 (SWAR when cheap, subset enumeration as last resort);
otherwise SWAR packed-field DP over capacities or values with
minimal field width, grouped by weight/value when duplicates
dominate, preceded by an LP-bound core reduction when the packed
DP digit work would be heavy.
"""

import os
from bisect import bisect_right
from collections import Counter
from itertools import accumulate, groupby
from operator import itemgetter


def list_dp(pairs, W):
    dp = [0] * (W + 1)
    for w, v in pairs:
        dp[w:] = [x if (x := b + v) > a else a for a, b in zip(dp[w:], dp)]
    return dp[W]

def _frontier(pairs, W, fmax, sh, M):
    # packed states: key = (w << sh) | (M - v); sort = w asc, v desc
    front = [M]
    for wi, vi in pairs:
        add = (wi << sh) - vi
        cand = [x + add for x in front]
        merged = sorted(front + cand)
        lows = [x & M for x in merged]
        best = list(accumulate(lows, min))
        front = [x for x, p in zip(merged, [M + 1] + best[:-1]) if (x & M) < p and (x >> sh) <= W]
        if len(front) > fmax:
            return None
    return front

def _enum_half(part, W, sh):
    M = (1 << sh) - 1
    keys = [0]
    for w, v in part:
        add = (w << sh) | v
        keys += [x + add for x in keys]
    keys = [x for x in keys if (x >> sh) <= W]
    keys.sort()
    vs = [x & M for x in keys]
    mx = list(accumulate(vs, max))
    keep = [x for x, p in zip(keys, [-1] + mx[:-1]) if (x & M) > p]
    return [x >> sh for x in keep], [x & M for x in keep]

def _combine(pw1, pv1, pw2, pv2, W):
    if len(pw1) > len(pw2):
        pw1, pv1, pw2, pv2 = pw2, pv2, pw1, pv1
    br = bisect_right
    return max((v1 + pv2[br(pw2, W - w1) - 1] for w1, v1 in zip(pw1, pv1)), default=0)

def halves(pairs, W, tv):
    # Returns None when a half frontier aborts (caller may prefer SWAR).
    h = len(pairs) // 2
    sh = tv.bit_length() or 1
    M = (1 << sh) - 1
    f1 = _frontier(pairs[:h], W, 512, sh, M)
    f2 = _frontier(pairs[h:], W, 512, sh, M)
    if f1 is None or f2 is None:
        return None
    pw1 = [x >> sh for x in f1]; pv1 = [M - (x & M) for x in f1]
    pw2 = [x >> sh for x in f2]; pv2 = [M - (x & M) for x in f2]
    return _combine(pw1, pv1, pw2, pv2, W)

def enum_halves(pairs, W, tv):
    h = len(pairs) // 2
    sh = tv.bit_length() or 1
    pw1, pv1 = _enum_half(pairs[:h], W, sh)
    pw2, pv2 = _enum_half(pairs[h:], W, sh)
    return _combine(pw1, pv1, pw2, pv2, W)

def small_n_solve(pairs, W, tv):
    ch = _swar_choice(pairs, W, tv)
    if ch[8] or ch[9]:
        dig_best, eff_best = (ch[4], ch[6]) if ch[0] <= ch[1] else (ch[5], ch[7])
        if eff_best * dig_best <= 300000:
            return _swar_run(pairs, W, tv, ch)
    r = halves(pairs, W, tv)
    if r is not None:
        return r
    return enum_halves(pairs, W, tv)

def pareto(pairs, W, fmax, tv):
    sh = tv.bit_length() or 1
    M = (1 << sh) - 1
    front = _frontier(pairs, W, fmax, sh, M)
    if front is None:
        return None
    return M - (front[-1] & M)

def swar_cap(pairs, W, tv, grouped):
    B = tv.bit_length() + 1
    k = B - 1
    F = (1 << B) - 1
    ONES = ((1 << ((W + 1) * B)) - 1) // F
    FULL = ONES * F
    HALL = ONES << k
    dig = (W + 1) * B // 30 + 1
    X = 0
    if grouped:
        neg = [(w, -v) for w, v in pairs]
        neg.sort()
        masks = {}
        for w, grp in groupby(neg, itemgetter(0)):
            vals = [-x[1] for x in grp]
            pref = list(accumulate(vals, initial=0))
            kmax = W // w
            lp = len(vals)
            if kmax > lp:
                kmax = lp
            X0 = X
            for kk in range(1, kmax + 1):
                s = kk * w
                mk = masks.get(s)
                if mk is None:
                    mk = FULL ^ ((1 << (s * B)) - 1)
                    masks[s] = mk
                C = ((X0 << (s * B)) + pref[kk] * ONES) & mk
                d = (X | HALL) - C
                m = d & HALL
                m -= m >> k
                X = C ^ ((X ^ C) & m)
    else:
        pairs.sort()
        if (W + 1) * B <= 4000000:
            masks = {}
            steps = []
            for w, v in pairs:
                s = w * B
                mk = masks.get(s)
                if mk is None:
                    mk = FULL ^ ((1 << s) - 1)
                    masks[s] = mk
                steps.append((s, v * ONES, mk))
            for s, add, mk in steps:
                C = ((X << s) + add) & mk
                d = (X | HALL) - C
                m = d & HALL
                m -= m >> k
                X = C ^ ((X ^ C) & m)
        else:
            steps = [(w * B, v * ONES) for w, v in pairs]
            for s, add in steps:
                C = ((X << s) + add) & (FULL ^ ((1 << s) - 1))
                d = (X | HALL) - C
                m = d & HALL
                m -= m >> k
                X = C ^ ((X ^ C) & m)
    return (X >> (W * B)) & F

def swar_val(pairs, W, tv, grouped):
    V = tv
    if grouped:
        lst = [(v, w) for w, v in pairs]
        lst.sort()
        groups = []
        maxpref = 0
        for v, grp in groupby(lst, itemgetter(0)):
            ws_ = [x[1] for x in grp]
            pref = list(accumulate(ws_, initial=0))
            kmax = V // v
            if kmax > len(ws_):
                kmax = len(ws_)
            if pref[kmax] > maxpref:
                maxpref = pref[kmax]
            groups.append((v, pref, kmax))
        B = (W + 1 + maxpref).bit_length() + 1
    else:
        maxw = max(w for w, v in pairs)
        B = (W + 1 + maxw).bit_length() + 1
    k = B - 1
    F = (1 << B) - 1
    ONES = ((1 << ((V + 1) * B)) - 1) // F
    FULL = ONES * F
    HALL = ONES << k
    X = (W + 1) * ONES & ~F
    if grouped:
        for v, pref, kmax in groups:
            X0 = X
            for kk in range(1, kmax + 1):
                C = (X0 << (kk * v * B)) + pref[kk] * ONES
                d = (X | HALL) - C
                m = d & HALL
                m -= m >> k
                X = X ^ ((X ^ C) & m)
    else:
        pairs.sort(key=itemgetter(1))
        steps = [(v * B, w * ONES) for w, v in pairs]
        for s, add in steps:
            C = (X << s) + add
            d = (X | HALL) - C
            m = d & HALL
            m -= m >> k
            X = X ^ ((X ^ C) & m)
    X &= FULL
    d = ((W * ONES) | HALL) - X
    ge = (d & HALL) >> k
    return (ge.bit_length() - 1) // B

def core_reduce(items, W):
    # LP-bound core reduction (v1 logic, leaner): fix items every
    # optimal solution agrees on, using fractional bounds in exact
    # efficiency order. items pre-filtered w<=W.
    # 80-bit scaled ratio key: exact order for weights <= 1e12
    # (distinct ratios differ by >= 1/(w1*w2) > 2^-80)
    it = sorted(items, key=lambda x: (x[1] << 80) // x[0], reverse=True)
    n = len(it)
    if n == 0:
        return 0, [], W
    ws, vs = [list(c) for c in zip(*it)]
    if max(ws) > 10 ** 12 and any(vs[i] * ws[i + 1] < vs[i + 1] * ws[i] for i in range(n - 1)):
        from functools import cmp_to_key
        it.sort(key=cmp_to_key(
            lambda a, b: (b[1] * a[0] > a[1] * b[0]) - (b[1] * a[0] < a[1] * b[0])))
        ws = [x[0] for x in it]; vs = [x[1] for x in it]
    pw = list(accumulate(ws, initial=0)); pv = list(accumulate(vs, initial=0))
    br = bisect_right
    s = br(pw, W) - 1
    if s >= n:
        return pv[n], [], W - pw[n]
    rem = W - pw[s]
    Ub, Un, Ud = pv[s], rem * vs[s], ws[s]
    # lower bound: prefix + greedy tail refill (break item cannot fit)
    L = pv[s]; S = set(); cap = rem
    for i in range(s + 1, n):
        if ws[i] <= cap:
            cap -= ws[i]; L += vs[i]; S.add(i)
    s_prefix = True
    mv = max(vs)
    if mv > L:
        L = mv; S = {vs.index(mv)}; s_prefix = False
    eq = Un == (L - Ub) * Ud
    core = []; base_v = 0; base_w = 0
    append = core.append
    pws = pw[s]
    C0 = pws + rem
    # i < s: out-bound refills from s onward; in-bound is the LP bound.
    # With the prefix lower bound, every i<s is in S.
    for i in range(s):
        k = br(pw, C0 + ws[i]) - 1
        bo = pv[k] - vs[i]
        if k < n:
            no = (C0 + ws[i] - pw[k]) * vs[k]; do = ws[k]
        else:
            no = 0; do = 1
        t = (L - bo) * do
        if no < t or (no == t and (s_prefix or i in S)):
            base_v += vs[i]; base_w += ws[i]
        elif eq and not s_prefix and i not in S:
            pass
        else:
            append(it[i])
    # i == s (break item)
    k = br(pw, pw[s + 1] + rem) - 1
    bo = pv[s] + pv[k] - pv[s + 1]
    no = (rem - (pw[k] - pw[s + 1])) * vs[k] if k < n else 0
    do = ws[k] if k < n else 1
    k2 = br(pw, W - ws[s]) - 1
    bi = vs[s] + pv[k2]
    ni = (W - ws[s] - pw[k2]) * vs[k2] if k2 < n else 0
    di = ws[k2] if k2 < n else 1
    t = (L - bo) * do
    if no < t or (no == t and s in S):
        base_v += vs[s]; base_w += ws[s]
    elif ni < (L - bi) * di or (ni == (L - bi) * di and s not in S):
        pass
    else:
        append(it[s])
    # i > s: out-bound is the LP bound; in-bound refills from the start
    for i in range(s + 1, n):
        if eq and i in S:
            base_v += vs[i]; base_w += ws[i]
            continue
        k = br(pw, W - ws[i]) - 1
        bi = vs[i] + pv[k]
        if k < n:
            ni = (W - ws[i] - pw[k]) * vs[k]; di = ws[k]
        else:
            ni = 0; di = 1
        t = (L - bi) * di
        if ni < t or (ni == t and i not in S):
            pass
        else:
            append(it[i])
    return base_v, core, W - base_w

def _swar_choice(pairs, W, tv):
    n = len(pairs)
    cw = Counter(map(itemgetter(0), pairs))
    steps_cap = sum(min(c, W // w) for w, c in cw.items())
    Bcap = tv.bit_length() + 1
    dig_cap = (W + 1) * Bcap // 30 + 1
    Bval = (W + 1 + max(map(itemgetter(0), pairs))).bit_length() + 1
    dig_val = (tv + 1) * Bval // 30 + 1
    cap_ok = (W + 1) * Bcap <= 60000000
    val_ok = (tv + 1) * Bval <= 60000000
    g_cap = steps_cap * 20 + 3 * n + 10 * len(cw) < 20 * n
    eff_cap = steps_cap if g_cap else n
    cost_cap = eff_cap * 20 + eff_cap * dig_cap // 200
    if val_ok and (dig_val <= dig_cap * 2 or tv <= (W + 1) * 4 or not cap_ok):
        cv = Counter(map(itemgetter(1), pairs))
        steps_val = sum(min(c, tv // v) for v, c in cv.items())
        g_val = steps_val * 20 + 3 * n + 10 * len(cv) < 20 * n
        eff_val = steps_val if g_val else n
        cost_val = eff_val * 20 + eff_val * dig_val // 200
    else:
        g_val = False
        eff_val = n
        cost_val = n * 20 + n * dig_val // 200
    if not cap_ok:
        cost_cap = 10 ** 18
    if not val_ok:
        cost_val = 10 ** 18
    return cost_cap, cost_val, g_cap, g_val, dig_cap, dig_val, eff_cap, eff_val, cap_ok, val_ok

def _swar_run(pairs, W, tv, ch):
    cost_cap, cost_val, g_cap, g_val = ch[0], ch[1], ch[2], ch[3]
    if cost_cap <= cost_val:
        return swar_cap(pairs, W, tv, g_cap)
    return swar_val(pairs, W, tv, g_val)

def solve_case(items, W):
    pairs = [(w, v) for w, v in items if w <= W and v > 0]
    if not pairs:
        return 0
    tw = sum(map(itemgetter(0), pairs))
    tv = sum(map(itemgetter(1), pairs))
    if tw <= W:
        return tv
    n = len(pairs)
    if n * (W + 1) <= 3000:
        return swar_cap(pairs, W, tv, False)
    if n <= 34:
        return small_n_solve(pairs, W, tv)
    ch = _swar_choice(pairs, W, tv)
    cost_cap, cost_val, g_cap, g_val, dig_cap, dig_val, eff_cap, eff_val, cap_ok, val_ok = ch
    if not cap_ok and not val_ok:
        # Outside the contest guarantee: bounded Pareto, then the
        # narrower SWAR side, then unbounded Pareto as last resort.
        r = pareto(pairs, W, 300000, tv)
        if r is not None:
            return r
        if (W + 1) * (tv.bit_length() + 1) <= 300000000:
            return swar_cap(pairs, W, tv, g_cap)
        if (tv + 1) * ((W + 1 + max(map(itemgetter(0), pairs))).bit_length() + 1) <= 300000000:
            return swar_val(pairs, W, tv, g_val)
        return pareto(pairs, W, 10 ** 9, tv)
    if cost_cap <= cost_val:
        dig_best, eff_best = dig_cap, eff_cap
    else:
        dig_best, eff_best = dig_val, eff_val
    if eff_best * dig_best > 30000:
        # Heavy SWAR digit work: LP core reduction first.
        base = 0
        cur, Wc = pairs, W
        for _pass in range(3):
            prev_len = len(cur)
            bv, core, W2 = core_reduce(cur, Wc)
            base += bv
            core = [(w, v) for w, v in core if w <= W2]
            if not core:
                return base
            if sum(map(itemgetter(0), core)) <= W2:
                return base + sum(map(itemgetter(1), core))
            shrunk = len(core) != prev_len
            cur, Wc = core, W2
            if not shrunk or len(cur) <= 64:
                break
            if _pass == 0 and len(cur) > 0.6 * prev_len:
                break
        tv_c = sum(map(itemgetter(1), cur))
        if len(cur) <= 34:
            return base + small_n_solve(cur, Wc, tv_c)
        if len(cur) * (Wc + 1) <= 3000:
            return base + swar_cap(cur, Wc, tv_c, False)
        return base + _swar_run(cur, Wc, tv_c, _swar_choice(cur, Wc, tv_c))
    return _swar_run(pairs, W, tv, ch)


def main():
    names = [f for f in os.listdir('/input') if f.endswith('.in')]
    name = names[0]
    with open('/input/' + name, 'rb') as fh:
        data = fh.read()
    nums = list(map(int, data.split()))
    pos = 1
    T = nums[0]
    answers = []
    for _ in range(T):
        N = nums[pos]
        W = nums[pos + 1]
        pos += 2
        seg = nums[pos:pos + 2 * N]
        pos += 2 * N
        items = list(zip(seg[0::2], seg[1::2]))
        answers.append(str(solve_case(items, W)))
    out = '/output/' + name[:-3] + '.out'
    with open(out, 'w') as fh:
        fh.write('\n'.join(answers) + '\n')


if __name__ == '__main__':
    main()
