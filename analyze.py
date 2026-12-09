import os

import matplotlib
matplotlib.use("Agg")           # 出力のみ。表示したければ消してください。
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import ticker
from matplotlib.colors import LogNorm, Normalize

# =============================================================================
P = 211          # (mod p) の p の指定

# 「最も時間がかかった」の測り方
#   "total"     ... 記録された数列の長さそのもの (過渡部 + 周期部)。FFT 向き。
#   "transient" ... 周期に入る/根に着くまでの歩数 mu だけ。
METRIC = "total"

INCLUDE_E = False   # 0除算で止まった軌道も対象に含めるか。

LOG_SCALE = True    # ヒートマップの色を対数スケールにするか。
SORT_BY_COSET = True   # 行 a / 列 b を剰余類ごとに並べ替えた図も出すか。
# =============================================================================

ST_C, ST_L, ST_E = 0, 1, 2


def score(entry):
    seq, st, mu, lam = entry
    return len(seq) if METRIC == "total" else mu

ST_NAME = {ST_C: "c (converged)", ST_L: "l (loop)", ST_E: "e (zero division)"}

# -----------------------------------------------------------------------------
# 軌道の計算
# -----------------------------------------------------------------------------

def newton_orbit(p, a, b, x0):
#    N(x) = (2x^3 - b)/(3x^2 + a) を反復する。
#
#    返り値 (seq, status, mu, lam):
#      seq    軌道。l なら末尾が重複値、c なら末尾が根、e なら末尾が f'=0 の点
#      mu     落ち着くまでの歩数(過渡部の長さ)。e のときは -1
#      lam    周期長。c なら 1、e なら 0
#
    seq, seen = [], {}
    x = x0
    while True:
        if x in seen:                       # 既出 -> ここから先は繰り返し
            seq.append(x)
            mu = seen[x]
            return seq, ST_L, mu, len(seq) - 1 - mu
        seen[x] = len(seq)
        seq.append(x)
        den = (3 * x * x + a) % p
        if den == 0:                        # f'(x) = 0 なので続けられない
            return seq, ST_E, -1, 0
        num = (2 * pow(x, 3, p) - b) % p
        nx = num * pow(den, p - 2, p) % p   # フェルマーの小定理で逆元
        if nx == x:                         # 不動点 = f の根
            return seq, ST_C, len(seq) - 1, 1
        x = nx


def collect(p):
    #全 (a,b,x0) の軌道を集める。hdf5 があればそこから軌道を読む。
    script_dir = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(script_dir, f"{p}.hdf5")
    orbits = {}
    if os.path.exists(path):
        import h5py
        with h5py.File(path, "r") as h:
            data = h["orbit_data"][:]
            # offset があればそれを使う。無い古いファイルは length から作る
            if "offset" in h:
                offset = h["offset"][:]
            else:
                length = h["length"][:]
                offset = np.zeros(p**3 + 1, np.int64)
                offset[1:] = np.cumsum(length.reshape(-1))
        print(f"{path} を読み込みました ({len(data)} ステップ)")
        for a in range(p):
            for b in range(p):
                for x0 in range(p):
                    i = (a * p + b) * p + x0
                    seq = [int(v) for v in data[offset[i]:offset[i + 1]]]
                    last = seq[-1]
                    if (3 * last * last + a) % p == 0:
                        st, mu, lam = ST_E, -1, 0
                    elif seq.count(last) == 2:
                        mu = seq.index(last)
                        st, lam = ST_L, len(seq) - 1 - mu
                    else:
                        st, mu, lam = ST_C, len(seq) - 1, 1
                    orbits[(a, b, x0)] = (seq, st, mu, lam)
    else:
        print(f"{path} が無いので直接計算します")
        for a in range(p):
            for b in range(p):
                for x0 in range(p):
                    orbits[(a, b, x0)] = newton_orbit(p, a, b, x0)
    return orbits


# -----------------------------------------------------------------------------
# 1. 最長軌道のフーリエ変換
# -----------------------------------------------------------------------------

def analyze_fft(p, orbits):
    cands = [(k, v) for k, v in orbits.items()
             if v[1] != ST_E or INCLUDE_E]
    best = max(score(v) for _, v in cands)
    ties = [k for k, v in cands if score(v) == best]
    key = ties[0]
    seq, st, mu, lam = orbits[key]
    a, b, x0 = key
    n = len(seq)

    print(f"\n--- 最も長かった軌道 ---")
    print(f"  (a, b, x0) = {key}   f(x) = x^3 + {a}x + {b}")
    print(f"  status = {ST_NAME[st]},  mu (落ち着くまで) = {mu},  lambda (周期) = {lam}")
    print(f"  同点の候補: {len(ties)} 個")
    print(f"  数列 (n={n}): {seq}")

    x = np.asarray(seq, float)

    # 方式A: 値をそのまま実数とみなす
    # 注意: mod p の値は円環上にあるので、p-1 と 0 は「隣」なのに
    #       実数として見ると p-1 だけ離れて見える。
    #       この方法の結果は論文内で否定。
    xa = x - x.mean()
    Fa = np.abs(np.fft.rfft(xa))
    fa = np.fft.rfftfreq(n)

    # 方式B: 加法指標 exp(2*pi*i*x/p) に写してから変換
    z = np.exp(2j * np.pi * x / p)
    Fb = np.abs(np.fft.fftshift(np.fft.fft(z))) / n
    fb = np.fft.fftshift(np.fft.fftfreq(n))

    fig, ax = plt.subplots(3, 1, figsize=(9, 9))

    ax[0].plot(seq, "o-", lw=1.2, ms=5, color="#1D9E75")
    if st == ST_L:
        ax[0].axvspan(mu, n - 1, color="#EF9F27", alpha=0.25,
                      label=f"cycle (period {lam})")
        ax[0].legend(loc="upper right", fontsize=9)
    ax[0].set_title(f"p={p}, a={a}, b={b}, x0={x0}  |  n={n}, "
                    f"transient={mu}, period={lam}")
    ax[0].set_xlabel("step")
    ax[0].set_ylabel("value in F_p")
    ax[0].set_ylim(-0.5, p - 0.5)
    ax[0].grid(alpha=0.3)

    ax[1].stem(fa, Fa, basefmt=" ")
    ax[1].set_title("A: FFT of raw residues (mean removed)")
    ax[1].set_xlabel("frequency [cycles/step]")
    ax[1].set_ylabel("|X|")
    ax[1].grid(alpha=0.3)

    ax[2].stem(fb, Fb, basefmt=" ")
    if lam > 1:
        for s in (-1, 1):
            ax[2].axvline(s / lam, color="#D85A30", ls="--", lw=1,
                          label="1/period" if s == 1 else None)
        ax[2].legend(loc="upper right", fontsize=9)
    ax[2].set_title("B: FFT of exp(2*pi*i*x/p)  (residues on the unit circle)")
    ax[2].set_xlabel("frequency [cycles/step]")
    ax[2].set_ylabel("|X| / n")
    ax[2].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(f"fft_p{p}.png", dpi=130)
    print(f"  -> fft_p{p}.png を保存しました")

    if n < 16:
        print(f"  [注意] n={n} は短すぎて周波数分解能がほとんどありません。"
              f"スペクトルを議論するなら p を大きくしてください。")


# -----------------------------------------------------------------------------
# 剰余類の計算（層の並べ替え用）
# -----------------------------------------------------------------------------

def discrete_log_table(p):
    n = p - 1
    factors = set()
    m = n
    d = 2
    while d * d <= m:
        if m % d == 0:
            factors.add(d)
            while m % d == 0:
                m //= d
        d += 1
    if m > 1:
        factors.add(m)

    g = 2
    while any(pow(g, n // q, p) == 1 for q in factors):
        g += 1

    log = {}
    x = 1
    for e in range(n):
        log[x] = e
        x = x * g % p
    return log


def coset_order(p, k, log):
    idx = np.gcd(k, p - 1)          # 剰余類の個数
    order, bounds = [0], []         # 0 は特別扱い（先頭に置く）
    for c in range(idx):
        grp = [v for v in range(1, p) if log[v] % idx == c]
        bounds.append(len(order))
        order.extend(grp)
    return np.array(order), bounds, idx


# -----------------------------------------------------------------------------
# 2. (a, b) ヒートマップ
# -----------------------------------------------------------------------------

def build_heat(p, orbits):
    heat = np.full((p, p), np.nan)
    for a in range(p):
        for b in range(p):
            best = -1
            for x0 in range(p):
                entry = orbits[(a, b, x0)]
                if entry[1] == ST_E and not INCLUDE_E:
                    continue
                v = score(entry)
                if v > best:
                    best = v
            if best >= 0:
                heat[a, b] = best
    return heat


def make_norm(heat):
    vmin = np.nanmin(heat)
    vmax = np.nanmax(heat)
    if not LOG_SCALE:
        return Normalize(vmin=vmin, vmax=vmax)
    # LogNorm は正の値しか扱えないので念のため下限を 1 で押さえる
    return LogNorm(vmin=max(vmin, 1), vmax=vmax)


def add_colorbar(fig, im, ax, label):
    cbar = fig.colorbar(im, ax=ax, label=label)
    if LOG_SCALE:
        # 対数軸だと目盛りが 10^1 のような指数表示になるので、整数に直す
        lo, hi = im.norm.vmin, im.norm.vmax
        ticks = [t for t in (1, 2, 3, 5, 7, 10, 15, 20, 30, 50, 70, 100,
                             150, 200, 300, 500) if lo <= t <= hi]
        if len(ticks) >= 2:
            cbar.set_ticks(ticks)
        cbar.ax.yaxis.set_major_formatter(ticker.ScalarFormatter())
        cbar.ax.yaxis.set_minor_formatter(ticker.NullFormatter())
    return cbar


def analyze_heatmap(p, heat):
    n_nan = int(np.isnan(heat).sum())
    print(f"\n--- ヒートマップ ---")
    print(f"  最大 {np.nanmax(heat):.0f} ステップ, 平均 {np.nanmean(heat):.2f} ステップ")
    print(f"  最小 {np.nanmin(heat):.0f} ステップ")
    print(f"  全 x_0 が 0除算だった (a,b): {n_nan} / {p*p}")
    print(f"  カラースケール: {'対数' if LOG_SCALE else '線形'}")

    fig, ax = plt.subplots(figsize=(7, 6))
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad("#D3D1C7")          # 全滅した (a,b) は灰色
    im = ax.imshow(heat, origin="lower", cmap=cmap, interpolation="nearest",
                   norm=make_norm(heat),
                   extent=(-0.5, p - 0.5, -0.5, p - 0.5))
    add_colorbar(fig, im, ax, f"max {METRIC} steps over all x0")
    ax.set_xlabel("b")
    ax.set_ylabel("a")
    scale = "log" if LOG_SCALE else "linear"
    ax.set_title(f"p={p}: longest orbit over all x0  (metric: {METRIC}, {scale} color)\n"
                 f"(gray = every x0 hit a zero division)")
    if p <= 20:
        for a in range(p):
            for b in range(p):
                if not np.isnan(heat[a, b]):
                    ax.text(b, a, int(heat[a, b]), ha="center", va="center",
                            fontsize=8, color="w")
    fig.tight_layout()
    fig.savefig(f"heatmap_p{p}.png", dpi=130)
    print(f"  -> heatmap_p{p}.png を保存しました")


# -----------------------------------------------------------------------------
# 3. 剰余類で並べ替えた「層」の図
# -----------------------------------------------------------------------------

def analyze_layers(p, heat):
#    行 a を平方剰余類、列 b を立方剰余類でまとめ直して描く。
#
#    (a,b) ~ (a/l^2, b/l^3) の対称性があるので、
#      a は 2 つの剰余類（+ a=0）、
#      b は gcd(3,p-1) 個の剰余類（+ b=0）
#    に分かれ、同じ剰余類の行どうしは値の並べ替えでしかない。
#    並べ替えるとそれが横縞・縦縞として見える。
#

    log = discrete_log_table(p)
    ra, ba, ia = coset_order(p, 2, log)
    rb, bb, ib = coset_order(p, 3, log)
    H = heat[np.ix_(ra, rb)]

    print(f"\n--- 層（剰余類ごとの並べ替え）---")
    print(f"  行 a: {ia} 個の剰余類 + a=0")
    print(f"  列 b: {ib} 個の剰余類 + b=0   (p mod 3 = {p % 3})")
    for c in range(ia):
        lo = ba[c]
        hi = ba[c + 1] if c + 1 < len(ba) else p
        print(f"    a の剰余類 {c}: 平均 {np.nanmean(heat[ra[lo:hi], :]):.3f}")
    for c in range(ib):
        lo = bb[c]
        hi = bb[c + 1] if c + 1 < len(bb) else p
        print(f"    b の剰余類 {c}: 平均 {np.nanmean(heat[:, rb[lo:hi]]):.3f}")

    fig, ax = plt.subplots(figsize=(7, 6))
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad("#D3D1C7")
    im = ax.imshow(H, origin="lower", cmap=cmap, interpolation="nearest",
                   norm=make_norm(heat))
    add_colorbar(fig, im, ax, f"max {METRIC} steps over all x0")
    for x in ba[1:]:
        ax.axhline(x - 0.5, color="w", lw=0.8, alpha=0.8)
    for y in bb[1:]:
        ax.axvline(y - 0.5, color="w", lw=0.8, alpha=0.8)
    ax.set_xlabel(f"b, grouped by cubic residue class ({ib} classes)")
    ax.set_ylabel(f"a, grouped by quadratic residue class ({ia} classes)")
    scale = "log" if LOG_SCALE else "linear"
    ax.set_title(f"p={p}: rows/cols sorted by coset ({scale} color)\n"
                 f"white lines = class boundaries")
    fig.tight_layout()
    fig.savefig(f"layers_p{p}.png", dpi=130)
    print(f"  -> layers_p{p}.png を保存しました")


if __name__ == "__main__":
    print(f"p = {P}")
    orbits = collect(P)
    analyze_fft(P, orbits)
    heat = build_heat(P, orbits)
    analyze_heatmap(P, heat)
    if SORT_BY_COSET:
        analyze_layers(P, heat)
