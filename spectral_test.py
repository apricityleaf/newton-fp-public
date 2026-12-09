# 軌道列の並び順の乱雑さを並べ替え検定で調べる。
#
# 使い方:  python spectral_test.py [p a b x0]
# 既定値は報告書 2.4 節の軌道 (p=2796203, a=16297, b=31415, x0=141685)。
#
# 統計量:
#   z_n = exp(2*pi*i*x_n/p),  F_k = (1/N) * sum_n z_n * exp(-2*pi*i*k*n/N)
#   M   = max_{1<=k<=N-1} |F_k|                 (最大成分)
#   KS  = |F_k|^2 / mean(|F_k|^2) の経験分布と指数分布 Exp(1) の最大差
# 同じ値の集合を無作為に並べ替えた列 (SHUFFLES 通り) で M と KS の分布を作り、
# 「並べ替えた列のうち、統計量が実測値以上になった割合」を出力する。
# 乱数の種は固定している。

import sys
import numpy as np

SHUFFLES = 1500
SEED = 20261110


def orbit(p, a, b, x0):
    # 最初に値が重複するか零除算で止まるまでの相異なる値の列。
    seen, xs, x = set(), [], x0
    while x not in seen:
        seen.add(x)
        xs.append(x)
        d = (3 * x * x + a) % p
        if d == 0:
            break
        x = (2 * x * x * x - b) * pow(d, p - 2, p) % p
    return np.array(xs, dtype=np.int64)


def stats(xs, p):
    n = len(xs)
    F = np.fft.fft(np.exp(2j * np.pi * xs / p))[1:] / n
    m = np.abs(F).max()
    u = np.sort(np.abs(F) ** 2)
    u = u / u.mean()
    cdf = 1.0 - np.exp(-u)
    k = np.arange(1, len(u) + 1)
    ks = max((k / len(u) - cdf).max(), (cdf - (k - 1) / len(u)).max())
    return m, ks


def main():
    p, a, b, x0 = (int(v) for v in sys.argv[1:5]) if len(sys.argv) >= 5 \
        else (2796203, 16297, 31415, 141685)
    xs = orbit(p, a, b, x0)
    n = len(xs)
    m, ks = stats(xs, p)
    rng = np.random.default_rng(SEED)
    sm, sk = zip(*(stats(rng.permutation(xs), p) for _ in range(SHUFFLES)))
    print(f"p={p} a={a} b={b} x0={x0}  N={n}")
    print(f"M  = {m:.4f}  (sqrt(ln N / N) = {np.sqrt(np.log(n) / n):.4f})")
    print(f"   並べ替えた列で M 以上になった割合:  {np.mean(np.array(sm) >= m):.3f}")
    print(f"KS = {ks:.4f}")
    print(f"   並べ替えた列で KS 以上になった割合: {np.mean(np.array(sk) >= ks):.3f}")


if __name__ == "__main__":
    main()
