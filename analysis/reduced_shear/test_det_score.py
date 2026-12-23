"""score3 (minimum per direction): equal to ESR v0.2.1 when all resolved, to the old rule for a diagonal H; >= k log 2; unchanged by rescaling"""
import os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import det_score as S
rng = np.random.default_rng(1)
n = dict(resolved=0, diag=0, snapped=0); worst = dict(esr=0, old=0, scale=0); low = np.inf
for i in range(20000):
    k = rng.integers(1, 5); Q = np.linalg.qr(rng.normal(size=(k, k)))[0]
    H = Q @ np.diag(10 ** rng.uniform(-2, 4, k)) @ Q.T if i % 4 else np.diag(10 ** rng.uniform(-2, 4, k))
    p = rng.normal(size=k) * 10 ** rng.uniform(-1, 1.5); all_ = np.ones(k, bool)
    c = S.codelen_floor(H, p, all_); w = S.scaled_eigs(H, p)[0]; low = min(low, c - k * np.log(2))
    if w[0] >= 1 and np.all(np.abs(p) >= np.sqrt(12 / np.diag(H))):
        n['resolved'] += 1; worst['esr'] = max(worst['esr'], abs(c - S.codelen_det(H, p, all_)))
    if i % 4 == 0:
        n['diag'] += 1; worst['old'] = max(worst['old'], abs(c - np.sum(np.log(2) + np.maximum(0, np.log(np.abs(p) * np.sqrt(np.diag(H) / 12))))))
    def mk(H, p):
        def refit(q, kept):
            q = q.copy()
            if kept is not None and np.any(kept):
                q[kept] = p[kept] + np.linalg.solve(H[np.ix_(kept, kept)], H[np.ix_(kept, ~kept)] @ p[~kept])
            return 5 + 0.5 * (q - p) @ H @ (q - p), q
        return S.score3(H, p, 5.0, refit)
    s = 10 ** rng.uniform(-3, 3, k); a, b = mk(H, p), mk(H / np.outer(s, s), p * s)
    n['snapped'] += a['status'] == 'snapped'; assert a['total'] <= 5 + c + 1e-9
    worst['scale'] = max(worst['scale'], abs(a['total'] - b['total']))
print(n, 'worst', worst, 'lowest c - k log 2', low)
H = np.array([[1, .99], [.99, 1]]); p = np.ones(2); print('r = 0.99 example: ESR', S.codelen_det(H, p, p > 0), 'floor', S.codelen_floor(H, p, p > 0))
