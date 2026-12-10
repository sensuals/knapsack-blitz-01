# Exact 0/1 knapsack: SWAR packed-field DP (capacity/value side,
# grouped when duplicates dominate), LP-bound core reduction for
# heavy digit work, packed Pareto meet-in-the-middle for n <= 34.
import os; bp = 1073741823; bu = 1099511627775

def cap_solve(ws, vs, W, tv):
    B = tv.bit_length() + 1; k = B - 1; F = (1 << B) - 1; aw = ((1 << (W + 1) * B) - 1) // F
    bc = aw * F; ax = aw << k; a5 = sorted([w << 30 | v for w, v in zip(ws, vs)]); n = len(a5)
    X = 0; ag = False
    if n > 2000:
        an = []; af = 0; a = 0
        for i in range(1, n + 1):
            if i == n or a5[i] >> 30 != a5[a] >> 30:
                w = a5[a] >> 30; c = i - a; q = W // w; af += c if c < q else q
                an.append((w, a, i)); a = i
        ag = af * 2 < n
    if ag:
        at = {}
        for w, a, b in an:
            av = W // w
            if av > b - a:
                av = b - a
            a3 = [0] * (av + 1); a2 = 0
            for i in range(av):
                a2 += a5[b - 1 - i] & bp; a3[i + 1] = a2
            X0 = X; sB = w * B
            for kk in range(1, av + 1):
                s = kk * sB; mk = at.get(s)
                if mk is None:
                    mk = bc ^ (1 << s) - 1; at[s] = mk
                C = (X0 << s) + a3[kk] * aw & mk; d = (X | ax) - C; m = d & ax; m -= m >> k
                X = C ^ (X ^ C) & m
    else:
        lw = -1; s = 0; mk = 0
        for bg in a5:
            w = bg >> 30
            if w != lw:
                lw = w; s = w * B; mk = bc ^ (1 << s) - 1
            C = (X << s) + (bg & bp) * aw & mk; d = (X | ax) - C; m = d & ax; m -= m >> k
            X = C ^ (X ^ C) & m
    return X >> W * B & F

def val_solve(ws, vs, W, tv):
    a5 = sorted([v << 40 | w for w, v in zip(ws, vs)]); n = len(a5); ag = False
    if n > 2000:
        an = []; af = 0; a = 0
        for i in range(1, n + 1):
            if i == n or a5[i] >> 40 != a5[a] >> 40:
                v = a5[a] >> 40; c = i - a; q = tv // v; af += c if c < q else q
                an.append((v, a, i)); a = i
        ag = af * 2 < n
    if ag:
        aq = []; ae = 0
        for v, a, b in an:
            av = tv // v
            if av > b - a:
                av = b - a
            a3 = [0] * (av + 1); a2 = 0
            for i in range(av):
                a2 += a5[a + i] & bu; a3[i + 1] = a2
            if a2 > ae:
                ae = a2
            aq.append((v, a3, av))
        B = (W + 1 + ae).bit_length() + 1
    else:
        B = (W + 1 + max(ws)).bit_length() + 1
    k = B - 1; F = (1 << B) - 1; aw = ((1 << (tv + 1) * B) - 1) // F; bc = aw * F; ax = aw << k
    X = (W + 1) * aw & ~F
    if ag:
        for v, a3, av in aq:
            X0 = X; sB = v * B
            for kk in range(1, av + 1):
                C = (X0 << kk * sB) + a3[kk] * aw; d = (X | ax) - C; m = d & ax; m -= m >> k
                X = X ^ (X ^ C) & m
    else:
        lv = -1; s = 0
        for bg in a5:
            v = bg >> 40
            if v != lv:
                lv = v; s = v * B
            C = (X << s) + (bg & bu) * aw; d = (X | ax) - C; m = d & ax; m -= m >> k
            X = X ^ (X ^ C) & m
    X &= bc; ge = (W * aw | ax) - X & ax
    return (ge.bit_length() - 1 - k) // B

def swar_run(ws, vs, W, tv):
    ay = tv.bit_length() + 1; ah = (W + 1) * ay // 30 + 1; az = (W + 1 + max(ws)).bit_length() + 1
    ad = (tv + 1) * az // 30 + 1; ao = (W + 1) * ay <= 60000000; aj = (tv + 1) * az <= 60000000
    if ao and (not aj or ah <= ad):
        return (cap_solve(ws, vs, W, tv), ah)
    if aj:
        return (val_solve(ws, vs, W, tv), ad)
    return (None, 0)

def core(ws, vs, W):
    n = len(ws); a5 = [(v << 80) // w for w, v in zip(ws, vs)]
    au = sorted(range(n), key=a5.__getitem__, reverse=True); ws = [ws[i] for i in au]
    vs = [vs[i] for i in au]; pw = [0] * (n + 1); pv = [0] * (n + 1)
    for i in range(n):
        pw[i + 1] = pw[i] + ws[i]; pv[i + 1] = pv[i] + vs[i]
    lo, hi = (0, n + 1)
    while lo < hi:
        bt = (lo + hi) // 2
        if pw[bt] <= W:
            lo = bt + 1
        else:
            hi = bt
    s = lo - 1
    if s >= n:
        return (pv[n], [], [], W - pw[n])
    be = W - pw[s]; Ub, Un, Ud = (pv[s], be * vs[s], ws[s]); L = pv[s]; S = set(); bd = be
    for i in range(s + 1, n):
        if ws[i] <= bd:
            bd -= ws[i]; L += vs[i]; S.add(i)
    ac = True; mv = max(vs)
    if mv > L:
        L = mv; S = {vs.index(mv)}; ac = False
    eq = Un == (L - Ub) * Ud; C0 = pw[s] + be
    qs = [C0 + ws[i] for i in range(s)] + [pw[s + 1] + be, W - ws[s]] + [W - ws[i] for i in range(s + 1, n)]
    ak = sorted([q << 20 | i for i, q in enumerate(qs)]); ks = [0] * len(qs); j = 0
    for p in ak:
        q = p >> 20
        while j <= n and pw[j] <= q:
            j += 1
        ks[p & 1048575] = j - 1
    ab = []; al = 0; ai = 0
    for i in range(s):
        k = ks[i]; bo = pv[k] - vs[i]
        if k < n:
            no = (C0 + ws[i] - pw[k]) * vs[k]; do = ws[k]
        else:
            no = 0; do = 1
        t = (L - bo) * do
        if no < t or (no == t and (ac or i in S)):
            al += vs[i]; ai += ws[i]
        elif eq and (not ac) and (i not in S):
            pass
        else:
            ab.append(i)
    k = ks[s]; bo = pv[s] + pv[k] - pv[s + 1]
    no = (be - (pw[k] - pw[s + 1])) * vs[k] if k < n else 0; do = ws[k] if k < n else 1
    k2 = ks[s + 1]; bi = vs[s] + pv[k2]; ni = (W - ws[s] - pw[k2]) * vs[k2] if k2 < n else 0
    di = ws[k2] if k2 < n else 1; t = (L - bo) * do
    if no < t or (no == t and s in S):
        al += vs[s]; ai += ws[s]
    elif ni < (L - bi) * di or (ni == (L - bi) * di and s not in S):
        pass
    else:
        ab.append(s)
    for i in range(s + 1, n):
        if eq and i in S:
            al += vs[i]; ai += ws[i]; continue
        k = ks[i + 1]; bi = vs[i] + pv[k]
        if k < n:
            ni = (W - ws[i] - pw[k]) * vs[k]; di = ws[k]
        else:
            ni = 0; di = 1
        t = (L - bi) * di
        if ni < t or (ni == t and i not in S):
            pass
        else:
            ab.append(i)
    return (al, [ws[i] for i in ab], [vs[i] for i in ab], W - ai)

def frontier(ar, W, sh, M, a0):
    ap = [M]
    for w, v in ar:
        br = (w << sh) - v; am = sorted(ap + [x + br for x in ap]); nf = []; a7 = M + 1
        for x in am:
            if x >> sh > W:
                break
            lv = x & M
            if lv < a7:
                a7 = lv; nf.append(x)
        ap = nf
        if len(ap) > a0:
            return None
    return ap

def combine(bs, bh, bn, bm, W):
    a7 = 0; j = 0; m2 = len(bn)
    for i in range(len(bs) - 1, -1, -1):
        bj = W - bs[i]
        while j < m2 and bn[j] <= bj:
            j += 1
        if j:
            s = bh[i] + bm[j - 1]
            if s > a7:
                a7 = s
    return a7

def enum_half(ar, W, sh, M):
    a5 = [0]
    for w, v in ar:
        br = w << sh | v; a5 += [x + br for x in a5]
    a5 = sorted([x for x in a5 if x >> sh <= W]); pw = []; pv = []; mx = -1
    for x in a5:
        vv = x & M
        if vv > mx:
            mx = vv; pw.append(x >> sh); pv.append(vv)
    return (pw, pv)

def small_solve(ws, vs, W, tv):
    n = len(ws); ay = tv.bit_length() + 1; ah = (W + 1) * ay // 30 + 1
    az = (W + 1 + max(ws)).bit_length() + 1; ad = (tv + 1) * az // 30 + 1
    ao = (W + 1) * ay <= 60000000; aj = (tv + 1) * az <= 60000000
    if ao and (not aj or ah <= ad) and (n * ah <= 300000):
        return cap_solve(ws, vs, W, tv)
    if aj and n * ad <= 300000:
        return val_solve(ws, vs, W, tv)
    ar = list(zip(ws, vs)); h = n // 2; sh = tv.bit_length() or 1; M = (1 << sh) - 1
    f1 = frontier(ar[:h], W, sh, M, 1024)
    f2 = frontier(ar[h:], W, sh, M, 1024) if f1 is not None else None
    if f2 is not None:
        return combine([x >> sh for x in f1], [M - (x & M) for x in f1], [x >> sh for x in f2], [M - (x & M) for x in f2], W)
    bs, bh = enum_half(ar[:h], W, sh, M); bn, bm = enum_half(ar[h:], W, sh, M)
    return combine(bs, bh, bn, bm, W)

def pareto_solve(ws, vs, W, tv):
    sh = tv.bit_length() or 1; M = (1 << sh) - 1; ar = list(zip(ws, vs))
    ap = frontier(ar, W, sh, M, 200000)
    if ap is not None:
        return M - (ap[-1] & M)
    if (W + 1) * (tv.bit_length() + 1) <= 300000000:
        return cap_solve(ws, vs, W, tv)
    if (tv + 1) * ((W + 1 + max(ws)).bit_length() + 1) <= 300000000:
        return val_solve(ws, vs, W, tv)
    ap = frontier(ar, W, sh, M, 1 << 62)
    return M - (ap[-1] & M)

def solve(ws, vs, W):
    if not ws:
        return 0
    if sum(ws) <= W:
        return sum(vs)
    bb = 0
    if max(ws) > W or min(vs) <= 0 or min(ws) == 0:
        bf = []; bk = []
        for w, v in zip(ws, vs):
            if w == 0:
                if v > 0:
                    bb += v
            elif w <= W and v > 0:
                bf.append(w); bk.append(v)
        ws, vs = (bf, bk)
        if not ws:
            return bb
        if sum(ws) <= W:
            return bb + sum(vs)
    n = len(ws)
    if n == 1:
        return bb + vs[0]
    tv = sum(vs)
    if n * (W + 1) <= 3000:
        return bb + cap_solve(ws, vs, W, tv)
    if n <= 34:
        return bb + small_solve(ws, vs, W, tv)
    ay = tv.bit_length() + 1; ah = (W + 1) * ay // 30 + 1; mw = max(ws)
    az = (W + 1 + mw).bit_length() + 1; ad = (tv + 1) * az // 30 + 1; ao = (W + 1) * ay <= 60000000
    aj = (tv + 1) * az <= 60000000
    if not ao and (not aj):
        return bb + pareto_solve(ws, vs, W, tv)
    aa = ah if ao and (not aj or ah <= ad) else ad
    if n * aa > 30000 and n <= 5000 and (mw <= 10 ** 12):
        a9 = 0; bw, bq, Wc = (ws, vs, W)
        for ps in range(3):
            ba = len(bw); bv, bw, bq, Wc = core(bw, bq, Wc); a9 += bv; bf = []; bk = []
            for w, v in zip(bw, bq):
                if w <= Wc:
                    bf.append(w); bk.append(v)
            bw, bq = (bf, bk)
            if not bw:
                return bb + a9
            if sum(bw) <= Wc:
                return bb + a9 + sum(bq)
            if len(bw) == ba or len(bw) <= 64:
                break
            if ps == 0 and len(bw) > 0.6 * ba:
                break
        a8 = sum(bq)
        if len(bw) <= 34:
            return bb + a9 + small_solve(bw, bq, Wc, a8)
        r, _ = swar_run(bw, bq, Wc, a8)
        if r is None:
            r = pareto_solve(bw, bq, Wc, a8)
        return bb + a9 + r
    if ao and (not aj or ah <= ad):
        return bb + cap_solve(ws, vs, W, tv)
    return bb + val_solve(ws, vs, W, tv)

def main():
    a4 = [f for f in os.listdir('/input') if f.endswith('.in')][0]
    a6 = open('/input/' + a4, 'rb').read(); a1 = list(map(int, a6.split())); bx = []; p = 1
    for _ in range(a1[0]):
        N = a1[p]; W = a1[p + 1]; p += 2
        bx.append(str(solve(a1[p:p + 2 * N:2], a1[p + 1:p + 2 * N:2], W))); p += 2 * N
    bl = ('\n'.join(bx) + '\n').encode()
    fd = os.open('/output/' + a4[:-3] + '.out', os.O_WRONLY | os.O_CREAT | os.O_TRUNC)
    while bl:
        bl = bl[os.write(fd, bl):]
    os._exit(0)
if __name__ == '__main__':
    main()
