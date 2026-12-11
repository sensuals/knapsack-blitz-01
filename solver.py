# Exact 0/1 knapsack solver: unified SWAR packed-field DP
# (capacity or value side, grouped when duplicates dominate),
# LP-bound core reduction for heavy digit work, Pareto frontier
# halves / packed meet-in-the-middle for small or very wide
# instances. Imported lazily by main.py only on heavy cases.
M40 = (1 << 40) - 1

def swar(ws, vs, W, tv, cap):
    if cap:
        a = sorted([w << 40 | v for w, v in zip(ws, vs)]); B = tv.bit_length() + 1; D = W
    else:
        a = sorted([v << 40 | w for w, v in zip(ws, vs)]); D = tv
    n = len(a); gr = False; gs = []
    if n > 2000:
        ef = 0; st = 0
        for i in range(1, n + 1):
            if i == n or a[i] >> 40 != a[st] >> 40:
                c = i - st; q = D // (a[st] >> 40); ef += c if c < q else q
                gs.append((a[st] >> 40, st, i)); st = i
        gr = ef * 2 < n
    if gr:
        gp = []; ae = 0
        for key, st, en in gs:
            av = D // key
            if av > en - st:
                av = en - st
            pf = [0] * (av + 1); sm = 0
            for i in range(av):
                sm += a[en - 1 - i if cap else st + i] & M40; pf[i + 1] = sm
            if sm > ae:
                ae = sm
            gp.append((key, pf, av))
    if not cap:
        B = (W + 1 + (ae if gr else max(ws))).bit_length() + 1
    k = B - 1; F = (1 << B) - 1; aw = ((1 << (D + 1) * B) - 1) // F
    bc = aw * F; ax = aw << k; X = 0 if cap else (W + 1) * aw & ~F; mc = {}
    if gr:
        for key, pf, av in gp:
            X0 = X; sB = key * B
            for kk in range(1, av + 1):
                s = kk * sB; C = (X0 << s) + pf[kk] * aw
                if cap:
                    mk = mc.get(s)
                    if mk is None:
                        mk = bc ^ (1 << s) - 1; mc[s] = mk
                    C &= mk
                d = (X | ax) - C; m = d & ax; m -= m >> k
                X = (C if cap else X) ^ (X ^ C) & m
    else:
        lk = -1; s = 0; mk = 0
        for bg in a:
            key = bg >> 40
            if key != lk:
                lk = key; s = key * B
                if cap:
                    mk = bc ^ (1 << s) - 1
            C = (X << s) + (bg & M40) * aw
            if cap:
                C &= mk
            d = (X | ax) - C; m = d & ax; m -= m >> k
            X = (C if cap else X) ^ (X ^ C) & m
    if cap:
        return X >> W * B & F
    X &= bc; ge = (W * aw | ax) - X & ax
    return (ge.bit_length() - 1 - k) // B

def cost(ws, W, tv):
    ay = tv.bit_length() + 1; ah = (W + 1) * ay // 30 + 1
    az = (W + 1 + max(ws)).bit_length() + 1; ad = (tv + 1) * az // 30 + 1
    return (W + 1) * ay <= 60000000, (tv + 1) * az <= 60000000, ah, ad

def frontier(ar, W, sh, M, capn):
    ap = [M]
    for w, v in ar:
        b = (w << sh) - v; am = sorted(ap + [x + b for x in ap]); nf = []; lv = M + 1
        for x in am:
            if x >> sh > W:
                break
            t = x & M
            if t < lv:
                lv = t; nf.append(x)
        ap = nf
        if len(ap) > capn:
            return None
    return ap

def enum_h(ar, W, sh, M):
    a = [0]
    for w, v in ar:
        b = w << sh | v; a += [x + b for x in a]
    pw = []; pv = []; mx = -1
    for x in sorted(x for x in a if x >> sh <= W):
        vv = x & M
        if vv > mx:
            mx = vv; pw.append(x >> sh); pv.append(vv)
    return pw, pv

def comb(p1, v1, p2, v2, W):
    best = 0; j = 0; m = len(p2)
    for i in range(len(p1) - 1, -1, -1):
        lim = W - p1[i]
        while j < m and p2[j] <= lim:
            j += 1
        if j:
            s = v1[i] + v2[j - 1]
            if s > best:
                best = s
    return best

def small(ws, vs, W, tv):
    n = len(ws); ao, aj, ah, ad = cost(ws, W, tv)
    if ao and (not aj or ah <= ad) and n * ah <= 300000:
        return swar(ws, vs, W, tv, True)
    if aj and n * ad <= 300000:
        return swar(ws, vs, W, tv, False)
    ar = list(zip(ws, vs)); h = n // 2; sh = tv.bit_length() or 1; M = (1 << sh) - 1
    f1 = frontier(ar[:h], W, sh, M, 1024)
    f2 = frontier(ar[h:], W, sh, M, 1024) if f1 is not None else None
    if f2 is not None:
        return comb([x >> sh for x in f1], [M - (x & M) for x in f1],
                    [x >> sh for x in f2], [M - (x & M) for x in f2], W)
    p1, v1 = enum_h(ar[:h], W, sh, M); p2, v2 = enum_h(ar[h:], W, sh, M)
    return comb(p1, v1, p2, v2, W)

def pareto(ws, vs, W, tv):
    sh = tv.bit_length() or 1; M = (1 << sh) - 1; ar = list(zip(ws, vs))
    ap = frontier(ar, W, sh, M, 200000)
    if ap is not None:
        return M - (ap[-1] & M)
    if (W + 1) * (tv.bit_length() + 1) <= 300000000:
        return swar(ws, vs, W, tv, True)
    if (tv + 1) * ((W + 1 + max(ws)).bit_length() + 1) <= 300000000:
        return swar(ws, vs, W, tv, False)
    return M - (frontier(ar, W, sh, M, 1 << 62)[-1] & M)

def core(ws, vs, W):
    n = len(ws); key = [(v << 80) // w for w, v in zip(ws, vs)]
    od = sorted(range(n), key=key.__getitem__, reverse=True)
    ws = [ws[i] for i in od]; vs = [vs[i] for i in od]
    pw = [0] * (n + 1); pv = [0] * (n + 1)
    for i in range(n):
        pw[i + 1] = pw[i] + ws[i]; pv[i + 1] = pv[i] + vs[i]
    lo, hi = 0, n + 1
    while lo < hi:
        mid = (lo + hi) // 2
        if pw[mid] <= W:
            lo = mid + 1
        else:
            hi = mid
    s = lo - 1
    if s >= n:
        return pv[n], [], [], W - pw[n]
    be = W - pw[s]; L = pv[s]; S = set(); bd = be
    for i in range(s + 1, n):
        if ws[i] <= bd:
            bd -= ws[i]; L += vs[i]; S.add(i)
    ac = True; mv = max(vs)
    if mv > L:
        L = mv; S = {vs.index(mv)}; ac = False
    eq = be * vs[s] == (L - pv[s]) * ws[s]; C0 = pw[s] + be
    qs = [C0 + ws[i] for i in range(s)] + [pw[s + 1] + be, W - ws[s]] + [W - ws[i] for i in range(s + 1, n)]
    ks = [0] * len(qs); j = 0
    for p in sorted(q << 20 | i for i, q in enumerate(qs)):
        q = p >> 20
        while j <= n and pw[j] <= q:
            j += 1
        ks[p & 1048575] = j - 1
    ab = []; al = 0; ai = 0
    for i in range(s):
        k = ks[i]; bo = pv[k] - vs[i]
        no, do = ((C0 + ws[i] - pw[k]) * vs[k], ws[k]) if k < n else (0, 1)
        t = (L - bo) * do
        if no < t or (no == t and (ac or i in S)):
            al += vs[i]; ai += ws[i]
        elif eq and not ac and i not in S:
            pass
        else:
            ab.append(i)
    k = ks[s]; bo = pv[s] + pv[k] - pv[s + 1]
    no, do = ((be - (pw[k] - pw[s + 1])) * vs[k], ws[k]) if k < n else (0, 1)
    k2 = ks[s + 1]; bi = vs[s] + pv[k2]
    ni, di = ((W - ws[s] - pw[k2]) * vs[k2], ws[k2]) if k2 < n else (0, 1)
    t = (L - bo) * do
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
        ni, di = ((W - ws[i] - pw[k]) * vs[k], ws[k]) if k < n else (0, 1)
        t = (L - bi) * di
        if ni < t or (ni == t and i not in S):
            pass
        else:
            ab.append(i)
    return al, [ws[i] for i in ab], [vs[i] for i in ab], W - ai

def solve(ws, vs, W):
    bb = 0
    if ws and (max(ws) > W or min(vs) <= 0 or min(ws) == 0):
        fw = []; fv = []
        for w, v in zip(ws, vs):
            if w == 0:
                if v > 0:
                    bb += v
            elif w <= W and v > 0:
                fw.append(w); fv.append(v)
        ws, vs = fw, fv
    if not ws:
        return bb
    if sum(ws) <= W:
        return bb + sum(vs)
    n = len(ws)
    if n == 1:
        return bb + vs[0]
    tv = sum(vs)
    if n * (W + 1) <= 3000:
        return bb + swar(ws, vs, W, tv, True)
    if n <= 34:
        return bb + small(ws, vs, W, tv)
    ao, aj, ah, ad = cost(ws, W, tv)
    if not ao and not aj:
        return bb + pareto(ws, vs, W, tv)
    aa = ah if ao and (not aj or ah <= ad) else ad
    if n * aa > 30000 and n <= 5000 and max(ws) <= 10 ** 12:
        tot = 0; bw, bq, Wc = ws, vs, W
        for ps in range(3):
            ba = len(bw); bv, bw, bq, Wc = core(bw, bq, Wc); tot += bv
            fw = []; fv = []
            for w, v in zip(bw, bq):
                if w <= Wc:
                    fw.append(w); fv.append(v)
            bw, bq = fw, fv
            if not bw:
                return bb + tot
            if sum(bw) <= Wc:
                return bb + tot + sum(bq)
            if len(bw) == ba or len(bw) <= 64:
                break
            if ps == 0 and len(bw) > 0.6 * ba:
                break
        a8 = sum(bq)
        if len(bw) <= 34:
            return bb + tot + small(bw, bq, Wc, a8)
        ao, aj, ah, ad = cost(bw, Wc, a8)
        if ao and (not aj or ah <= ad):
            return bb + tot + swar(bw, bq, Wc, a8, True)
        if aj:
            return bb + tot + swar(bw, bq, Wc, a8, False)
        return bb + tot + pareto(bw, bq, Wc, a8)
    return bb + swar(ws, vs, W, tv, ao and (not aj or ah <= ad))
