# Exact 0/1 knapsack entry. Trivial and small instances are
# solved by the fast paths below; anything heavier lazily imports
# solver.py from this directory, so the full solver's compile cost
# is paid only on cases that need it.
import os, sys
sys.dont_write_bytecode = True

def fast(ws, vs, W):
    if not ws:
        return 0
    if min(ws) < 0 or min(vs) < 0:
        return None
    if sum(ws) <= W:
        return sum(vs)
    n = len(ws)
    if n == 1:
        return 0
    pairs = [(w, v) for w, v in zip(ws, vs) if w <= W and v > 0]
    if len(pairs) < n:
        if not pairs:
            return 0
        ws, vs = zip(*pairs)
        n = len(ws)
    if n * (W + 1) <= 12000:
        dp = [0] * (W + 1)
        for w, v in zip(ws, vs):
            for c in range(W, w - 1, -1):
                x = dp[c - w] + v
                if x > dp[c]:
                    dp[c] = x
        return dp[W]
    tv = sum(vs)
    if n * (tv + 1) <= 12000 and min(vs) > 0:
        INF = W + 1 + max(ws); dp = [INF] * (tv + 1); dp[0] = 0
        for w, v in zip(ws, vs):
            for c in range(tv, v - 1, -1):
                x = dp[c - v] + w
                if x < dp[c]:
                    dp[c] = x
        best = tv
        while dp[best] > W:
            best -= 1
        return best
    return None

def main():
    fn = [f for f in os.listdir('/input') if f.endswith('.in')][0]
    a = list(map(int, open('/input/' + fn, 'rb').read().split()))
    out = []; p = 1; solve = None
    for _ in range(a[0]):
        N = a[p]; W = a[p + 1]; p += 2
        ws = a[p:p + 2 * N:2]; vs = a[p + 1:p + 2 * N:2]; p += 2 * N
        r = fast(ws, vs, W)
        if r is None:
            if solve is None:
                sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
                from solver import solve
            r = solve(ws, vs, W)
        out.append(str(r))
    bl = ('\n'.join(out) + '\n').encode()
    fd = os.open('/output/' + fn[:-3] + '.out', os.O_WRONLY | os.O_CREAT | os.O_TRUNC)
    while bl:
        bl = bl[os.write(fd, bl):]
    os._exit(0)

if __name__ == '__main__':
    main()
