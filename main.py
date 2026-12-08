import os
from array import array
from bisect import bisect_right
from itertools import accumulate


def list_cap(items, W):
    dp = [0] * (W + 1)
    for w, v in items:
        for c in range(W, w - 1, -1):
            nv = dp[c - w] + v
            if nv > dp[c]:
                dp[c] = nv
    return dp[W]


def list_val(items, W):
    total_v = 0
    for _, v in items:
        total_v += v
    INF = W + 1
    dp = [INF] * (total_v + 1)
    dp[0] = 0
    cur = 0
    for w, v in items:
        for t in range(cur, -1, -1):
            x = dp[t]
            if x != INF:
                nv = x + w
                if nv < dp[t + v]:
                    dp[t + v] = nv if nv <= W else INF
        cur += v
    best = 0
    for i, x in enumerate(dp):
        if x <= W:
            best = i
    return best


def swar_cap(items, W, total_v):
    # DP over capacities packed into one big integer: field c (B bits)
    # holds the best value within capacity c. Each item shifts the packed
    # row by w fields, adds v to every field, and takes the field-wise
    # maximum via a SWAR compare. Field values stay below 2^(B-1), so the
    # guard bit in each field keeps the subtraction borrow-free.
    if total_v < (1 << 31):
        B = 32
        tc = 'I'
    else:
        B = 64
        tc = 'Q'
    F = (1 << B) - 1
    ONES = ((1 << ((W + 1) * B)) - 1) // F
    FULL = ONES * F
    HALL = ONES << (B - 1)
    X = 0
    masks = {}
    for w, v in items:
        C = ((X << (w * B)) + v * ONES) & FULL
        mk = masks.get(w)
        if mk is None:
            mk = FULL ^ ((1 << (w * B)) - 1)
            masks[w] = mk
        C &= mk
        D = (X | HALL) - C
        m = ((D & HALL) >> (B - 1)) * F
        X = C + ((D ^ HALL) & m)
    a = array(tc)
    a.frombytes(X.to_bytes((B // 8) * (W + 1), 'little'))
    return max(a)


def swar_val(items, W, total_v):
    # DP over values packed the same way: field t holds the lightest
    # weight achieving value t (W + 1 when unreachable or too heavy).
    # Fields below v also take w, partial value credit for the item:
    # any solution using partial credit is matched by taking the item's
    # full value at the same weight, so the optimum is unchanged.
    V = total_v
    B = 64
    F = (1 << B) - 1
    ONES = ((1 << ((V + 1) * B)) - 1) // F
    FULL = ONES * F
    HALL = ONES << (B - 1)
    X = (W + 1) * ONES & ~F
    for w, v in items:
        C = (X << (v * B)) + w * ONES
        D = (C | HALL) - X
        m = ((D & HALL) >> (B - 1)) * F
        X = X + ((D ^ HALL) & (FULL ^ m))
    a = array('Q')
    a.frombytes(X.to_bytes(8 * (V + 1), 'little'))
    for i in range(V, -1, -1):
        if a[i] <= W:
            return i
    return 0


def mitm(items, W):
    # Meet in the middle: enumerate both halves as packed (weight, value)
    # keys, prune the second half to non-dominated pairs, then walk the
    # first half in decreasing weight against a monotone pointer.
    n = len(items)
    h = n // 2

    def enum(part):
        keys = [0]
        for w, v in part:
            add = (w << 64) | v
            keys += [k + add for k in keys]
        return keys

    k1 = enum(items[:h])
    k2 = enum(items[h:])
    k2.sort()
    pw = []
    pv = []
    bestv = -1
    for k in k2:
        v = k & 0xFFFFFFFFFFFFFFFF
        if v > bestv:
            pw.append(k >> 64)
            pv.append(v)
            bestv = v
    k1.sort(reverse=True)
    ans = 0
    j = 0
    lp = len(pw)
    for k in k1:
        w = k >> 64
        if w > W:
            continue
        rem = W - w
        while j + 1 < lp and pw[j + 1] <= rem:
            j += 1
        tot = (k & 0xFFFFFFFFFFFFFFFF) + pv[j]
        if tot > ans:
            ans = tot
    return ans


def pareto(items, W, abort_above):
    # Non-dominated (weight, value) frontier, built item by item.
    # Returns None when the frontier grows past abort_above states.
    fw = [0]
    fv = [0]
    for w, v in items:
        sw = [x + w for x in fw]
        sv = [y + v for y in fv]
        nw = []
        nv = []
        a = b = 0
        la = len(fw)
        lb = len(sw)
        bestv = -1
        while a < la or b < lb:
            if b < lb and sw[b] > W:
                b = lb
                if a >= la:
                    break
            if b >= lb or (a < la and fw[a] <= sw[b]):
                cw = fw[a]
                cv = fv[a]
                a += 1
                if b < lb and sw[b] == cw:
                    if sv[b] > cv:
                        cv = sv[b]
                    b += 1
            else:
                cw = sw[b]
                cv = sv[b]
                b += 1
            if cv > bestv:
                nw.append(cw)
                nv.append(cv)
                bestv = cv
        fw = nw
        fv = nv
        if len(fw) > abort_above:
            return None
    return fv[-1]


def prune_by_weight(items, W):
    # At most floor(W / w) items of weight w can be taken, and the best
    # ones are the highest values, so the rest can never be used.
    buckets = {}
    for w, v in items:
        if w in buckets:
            buckets[w].append(v)
        else:
            buckets[w] = [v]
    out = []
    for w, vs in buckets.items():
        k = W // w
        if len(vs) > k:
            vs.sort(reverse=True)
            vs = vs[:k]
        for v in vs:
            out.append((w, v))
    return out


def core_reduce(items, W):
    # Fix items that every optimal solution agrees on, using fractional
    # (LP) bounds in efficiency order: an item is fixed in when the best
    # fractional fill without it cannot beat the best known solution (or
    # can only tie it while that solution contains the item), and fixed
    # out by the symmetric rule. With s the LP break item, removing an
    # item before s refills from s onward, forcing in an item after s
    # refills from the start, and the other two bounds equal the LP
    # bound. Returns (base_value, core, core_W).
    it = sorted((x for x in items if x[0] <= W),
                key=lambda x: x[1] / x[0], reverse=True)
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
    ws = [x[0] for x in it]
    vs = [x[1] for x in it]
    pw = list(accumulate(ws, initial=0))
    pv = list(accumulate(vs, initial=0))
    br = bisect_right
    s = br(pw, W) - 1
    if s >= n:
        return sum(vs), [], W - pw[n]
    rem_s = W - pw[s]
    Ub, Un, Ud = pv[s], rem_s * vs[s], ws[s]
    cap = W
    L = 0
    S = set()
    for i in range(n):
        if ws[i] <= cap:
            cap -= ws[i]
            L += vs[i]
            S.add(i)
    cap = W
    val = 0
    taken = set()
    for i in range(n):
        if i == s:
            continue
        if ws[i] <= cap:
            cap -= ws[i]
            val += vs[i]
            taken.add(i)
    if val > L:
        L, S = val, taken
    mv = max(vs)
    mi = vs.index(mv)
    if mv > L:
        L, S = mv, {mi}
    core = []
    base_v = 0
    base_w = 0
    pws = pw[s]
    pvs = pv[s]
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
            base_v += vs[i]
            base_w += ws[i]
        elif ni < (L - bi) * di or (ni <= (L - bi) * di and i not in S):
            pass
        else:
            core.append(it[i])
    return base_v, core, W - base_w


def solve_case(items, W):
    total_w = 0
    total_v = 0
    for w, v in items:
        total_w += w
        total_v += v
    if total_w <= W:
        return total_v
    n = len(items)
    if n * (W + 1) <= 2000:
        return list_cap(items, W)
    if n <= 30:
        if n * (total_v + 1) <= 2000:
            return list_val(items, W)
        r = pareto(items, W, 2000)
        if r is not None:
            return r
        return mitm(items, W)
    if n > 2000 and W <= 100000:
        items = prune_by_weight(items, W)
        n = len(items)
        total_v = sum(v for _, v in items)
        if n * (W + 1) <= 2000:
            return list_cap(items, W)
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
        if not shrunk or len(items) <= 30:
            break
    n = len(items)
    total_v = sum(v for _, v in items)
    if n * (W + 1) <= 2000:
        return base_v + list_cap(items, W)
    if n <= 30:
        if n * (total_v + 1) <= 2000:
            return base_v + list_val(items, W)
        r = pareto(items, W, 2000)
        if r is not None:
            return base_v + r
        return base_v + mitm(items, W)
    cap_B = 32 if total_v < (1 << 31) else 64
    cap_digits = (W + 1) * cap_B / 30
    val_digits = (total_v + 1) * 64 / 30
    digits = cap_digits if cap_digits <= val_digits else val_digits
    fstar = int(digits / 48)
    if fstar < 12:
        fstar = 12
    r = pareto(items, W, fstar)
    if r is not None:
        return base_v + r
    if cap_digits <= val_digits:
        return base_v + swar_cap(items, W, total_v)
    return base_v + swar_val(items, W, total_v)


def main():
    names = os.listdir('/input')
    name = names[0]
    for cand in names:
        if cand.endswith('.in'):
            name = cand
            break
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
        items = [(w, v) for w, v in zip(seg[0::2], seg[1::2])
                 if w <= W and v > 0]
        answers.append(str(solve_case(items, W)))
    out_name = name[:-3] + '.out' if name.endswith('.in') else name + '.out'
    with open('/output/' + out_name, 'w') as fh:
        fh.write('\n'.join(answers) + '\n')


if __name__ == '__main__':
    main()
