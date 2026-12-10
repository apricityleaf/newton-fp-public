# 論文用の図をまとめて生成する。
#
#    python make_figures.py
#
# カレントディレクトリの img/ に PNG を保存する。
# (p).hdf5 は不要。すべてその場で計算する（p=211 で数分）。
#
# 生成される図:
#    img/fig01_orbits_p13.png     p=13 の全軌道（3 つの終わり方）
#    img/fig02_circle_p13.png     軌道を単位円上に置いた図
#    img/fig02_heatmap_pair_p211.png  報告書の図 2（図 3 と図 4 を横に並べたもの）
#    img/fig03_heatmap_p211.png   (a,b) 平面のヒートマップ
#    img/fig04_layers_p211.png    剰余類で並べ替えた層の図
#    img/fig05_basin_p211.png     収束する x0 の割合
#    img/fig06_preimage.png       逆像の個数の分布 vs ランダム写像
#    img/fig07_spectrum.png       スペクトルと平方根キャンセル
#    img/fig08_rho.png            軌道長とサイクル数の比較

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize, LinearSegmentedColormap

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "img")
os.makedirs(OUT, exist_ok=True)

# 図の共通設定。フォントは日本語を使わない。∵豆腐文字化けを避ける。
plt.rcParams.update({
    "figure.dpi": 130,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
    "font.size": 8,
    "axes.labelsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "axes.grid": True,
    "grid.alpha": 0.3,
})

# 配色: アプリ「色のシミュレータ」で色弱の方の見え方をチェック済み。
# 3 色の組は全ての組み合わせで識別できることを検証済み。
# 印刷でも区別できるよう、図 1 ではマーカーの形も変えている。
BLUE, ORANGE, AQUA, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#a3a19a"
INK = "#0b0b0b"
SEQ = LinearSegmentedColormap.from_list("seq_blue", [
    "#f3f8fe", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf",
    "#184f95", "#0d366b", "#06203f"])


# -----------------------------------------------------------------------------
# 共通の計算
# -----------------------------------------------------------------------------

def inv_table(p):
    # inv[i] * i = 1 (mod p) を O(p) で作る。
    inv = np.zeros(p, np.int64)
    if p >= 2:
        inv[1] = 1
    for i in range(2, p):
        inv[i] = (p - (p // i) * inv[p % i] % p) % p
    return inv


def next_table(p, a, b, inv=None):
    # N(x) = (2x^3 - b)/(3x^2 + a)。f'(x)=0 の点は -1。
    if inv is None:
        inv = inv_table(p)
    x = np.arange(p, dtype=np.int64)
    den = (3 * x * x + a) % p
    num = (2 * (x ** 3 % p) - b) % p
    d = np.where(den == 0, 1, den)
    return np.where(den == 0, -1, num * inv[d] % p)


def orbit(nxt, x0):
    # 軌道を返す。(列, 状態, 過渡部の長さ, 周期)  状態は 'c'/'l'/'e'。
    seq, seen, x = [], {}, int(x0)
    while True:
        if x in seen:
            seq.append(x)
            mu = seen[x]
            return seq, "l", mu, len(seq) - 1 - mu
        seen[x] = len(seq)
        seq.append(x)
        nx = int(nxt[x])
        if nx < 0:
            return seq, "e", -1, 0
        if nx == x:
            return seq, "c", len(seq) - 1, 1
        x = nx


# -----------------------------------------------------------------------------
# 図 1: p=13 の全軌道
# -----------------------------------------------------------------------------

def fig01():
    p, a, b = 13, 1, 1
    nxt = next_table(p, a, b)
    color = {"c": AQUA, "l": BLUE, "e": ORANGE}
    marker = {"c": "^", "l": "o", "e": "s"}
    zo = {"l": 2, "e": 3, "c": 4}
    label = {"c": "converges", "l": "loop", "e": "zero division"}

    # 報告書の段幅（約 3.3 in）と同じ寸法で描き、縮小せずに貼る。
    # ∵ 縮小すると印刷時に目盛りの文字が読めないほど小さくなる。
    fig, ax = plt.subplots(figsize=(3.3, 1.8), layout="constrained")
    seen_label = set()
    for x0 in range(p):
        seq, st, mu, lam = orbit(nxt, x0)
        kw = {}
        if st not in seen_label:
            kw["label"] = label[st]
            seen_label.add(st)
        ax.plot(range(len(seq)), seq, marker=marker[st], ls="-", color=color[st],
                lw=1.2 if st != "l" else 0.8, ms=4 if st != "l" else 3,
                alpha=1.0 if st != "l" else 0.75, zorder=zo[st], **kw)
    ax.set_xlabel("step $n$")
    ax.set_ylabel("$x_n$")
    ax.set_yticks(range(0, p, 2))
    ax.set_ylim(-0.5, p - 0.5)
    h, l = ax.get_legend_handles_labels()
    order = [l.index(t) for t in ("converges", "zero division", "loop")]
    fig.legend([h[i] for i in order], [l[i] for i in order], loc="outside upper center",
               ncol=3, fontsize=7.5, frameon=False, handlelength=2.2)
    fig.savefig(f"{OUT}/fig01_orbits_p13.png", bbox_inches=None)
    plt.close(fig)
    print("fig01_orbits_p13.png")


# -----------------------------------------------------------------------------
# 図 2: 軌道を単位円上に置く
# -----------------------------------------------------------------------------

def fig02():
    p, a, b = 13, 1, 1
    nxt = next_table(p, a, b)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2))
    for ax, x0, ttl in zip(axes, [6, 0, 8],
                           ["converges", "loops", "zero division"]):
        seq, st, mu, lam = orbit(nxt, x0)
        th = 2 * np.pi * np.arange(p) / p
        ax.plot(np.cos(th), np.sin(th), "o", color="#C9C7BD", ms=5, zorder=1)
        for k in range(p):
            ax.annotate(str(k), (np.cos(th[k]) * 1.18, np.sin(th[k]) * 1.18),
                        ha="center", va="center", fontsize=7, color="#6B6862")
        t = 2 * np.pi * np.asarray(seq) / p
        ax.plot(np.cos(t), np.sin(t), "-", color=BLUE, lw=1.3, alpha=0.8, zorder=2)
        ax.plot(np.cos(t), np.sin(t), "o", color=BLUE, ms=7, zorder=3)
        ax.plot(np.cos(t[0]), np.sin(t[0]), "s", color=ORANGE, ms=9, zorder=4)
        ax.set_aspect("equal")
        ax.set_xlim(-1.4, 1.4)
        ax.set_ylim(-1.4, 1.4)
        ax.axis("off")
        ax.set_title(f"$x_0={x0}$: {ttl}\n{seq}", fontsize=9)
    fig.suptitle("Orbits placed on the unit circle  "
                 r"($x \mapsto e^{2\pi i x/p}$),  $p=13$", y=1.02)
    fig.savefig(f"{OUT}/fig02_circle_p13.png")
    plt.close(fig)
    print("fig02_circle_p13.png")


# -----------------------------------------------------------------------------
# ヒートマップ用の計算（図 3,4,5 で共有）
# -----------------------------------------------------------------------------

def heat_and_basin(p):
    """heat[a,b] = x0 全体での最長軌道長（0除算のみは NaN）
       basin[a,b] = 収束する x0 の割合"""
    inv = inv_table(p)
    heat = np.full((p, p), np.nan)
    basin = np.zeros((p, p))
    for a in range(p):
        for b in range(p):
            nxt = next_table(p, a, b, inv)
            best, conv = -1, 0
            for x0 in range(p):
                seq, st, mu, lam = orbit(nxt, x0)
                if st == "c":
                    conv += 1
                if st != "e" and len(seq) > best:
                    best = len(seq)
            if best >= 0:
                heat[a, b] = best
            basin[a, b] = conv / p
    return heat, basin


def discrete_log(p):
    n = p - 1
    f, m, d = set(), n, 2
    while d * d <= m:
        if m % d == 0:
            f.add(d)
            while m % d == 0:
                m //= d
        d += 1
    if m > 1:
        f.add(m)
    g = 2
    while any(pow(g, n // q, p) == 1 for q in f):
        g += 1
    log, x = {}, 1
    for e in range(n):
        log[x] = e
        x = x * g % p
    return log


def coset_order(p, k, log):
    idx = int(np.gcd(k, p - 1))
    order, bounds = [0], []
    for c in range(idx):
        bounds.append(len(order))
        order.extend(v for v in range(1, p) if log[v] % idx == c)
    return np.array(order), bounds, idx


def fig03_04_05(p=211):
    heat, basin = heat_and_basin(p)
    cmap = SEQ.copy()
    cmap.set_bad(ORANGE)          # 全ての x0 が零除算に至る (a,b)。数は少ない
    # 色の範囲は 5〜95 パーセンタイルに合わせる（線形目盛）。
    # ∵ 最小値・最大値に合わせると少数の外れ値に色の幅を取られ、
    #    大部分の点が同じ色に見えてしまうため。
    lo, hi = np.nanpercentile(heat, [5, 95])
    norm = Normalize(vmin=lo, vmax=hi)

    # --- 図 3: そのままのヒートマップ ---
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(heat, origin="lower", cmap=cmap, norm=norm,
                   interpolation="nearest", extent=(-0.5, p - 0.5, -0.5, p - 0.5))
    fig.colorbar(im, ax=ax, label="longest orbit over all $x_0$", extend="both")
    ax.set_xlabel("$b$")
    ax.set_ylabel("$a$")
    ax.set_title(f"$p={p}$: longest orbit length")
    ax.grid(False)
    fig.savefig(f"{OUT}/fig03_heatmap_p211.png")
    plt.close(fig)
    print("fig03_heatmap_p211.png")

    # --- 図 4: 剰余類で並べ替え ---
    log = discrete_log(p)
    ra, ba, ia = coset_order(p, 2, log)
    rb, bb, ib = coset_order(p, 3, log)
    H = heat[np.ix_(ra, rb)]
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(H, origin="lower", cmap=cmap, norm=norm, interpolation="nearest")
    fig.colorbar(im, ax=ax, label="longest orbit over all $x_0$", extend="both")
    for v in ba[1:]:
        ax.axhline(v - 0.5, color=INK, lw=1.2)
    for v in bb[1:]:
        ax.axvline(v - 0.5, color=INK, lw=1.2)
    ax.set_xlabel(f"$b$, sorted by cubic residue class ({ib} classes)")
    ax.set_ylabel(f"$a$, sorted by quadratic residue class ({ia} classes)")
    ax.set_title(f"$p={p}$: same data, rows and columns reordered")
    ax.grid(False)
    fig.savefig(f"{OUT}/fig04_layers_p211.png")
    plt.close(fig)
    print("fig04_layers_p211.png")

    # --- 報告書の図 2: 図 3 と図 4 を横に並べ、色の目盛りを共有する ---
    # 紙面の幅（約 7 in）と同じ寸法で描き、縮小せずに貼る。
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.85), layout="constrained")
    axs[0].imshow(heat, origin="lower", cmap=cmap, norm=norm,
                  interpolation="nearest", extent=(-0.5, p - 0.5, -0.5, p - 0.5))
    axs[0].set_xlabel("$b$")
    axs[0].set_ylabel("$a$")
    axs[0].set_title("in numerical order", fontsize=8)
    im = axs[1].imshow(H, origin="lower", cmap=cmap, norm=norm, interpolation="nearest")
    for v in ba[1:]:
        axs[1].axhline(v - 0.5, color=INK, lw=1.0)
    for v in bb[1:]:
        axs[1].axvline(v - 0.5, color=INK, lw=1.0)
    # 右図の行・列は並べ替え後の位置なので、数値の目盛りには意味がない。
    # 代わりに各帯の中央に剰余類の名前を付ける（先頭の 1 行・1 列は a=0, b=0）。
    def centers(bounds, n):
        edges = [0] + list(bounds) + [n]
        return [(edges[i] + edges[i + 1] - 1) / 2 for i in range(len(edges) - 1)]
    axs[1].set_yticks(centers(ba, p))
    axs[1].set_yticklabels(["0", "square", "non-\nsquare"][: len(ba) + 1])
    axs[1].set_xticks(centers(bb, p))
    axs[1].set_xticklabels((["0", "cube"] + [f"class {c}" for c in range(1, ib)])[: len(bb) + 1])
    axs[1].tick_params(length=0)
    axs[1].set_xlabel("$b$, grouped by cubic residue class")
    axs[1].set_ylabel("$a$, grouped by quadratic residue class")
    axs[1].set_title("same data, rows and columns reordered", fontsize=8)
    for ax in axs:
        ax.grid(False)
    fig.colorbar(im, ax=axs, label="longest orbit over all $x_0$", extend="both",
                 shrink=0.9)
    fig.savefig(f"{OUT}/fig02_heatmap_pair_p211.png", bbox_inches=None)
    plt.close(fig)
    print("fig02_heatmap_pair_p211.png")

    # --- 図 5: 収束する x0 の割合 ---
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(basin, origin="lower", cmap=SEQ, interpolation="nearest",
                   extent=(-0.5, p - 0.5, -0.5, p - 0.5))
    fig.colorbar(im, ax=ax, label="fraction of $x_0$ that converge")
    ax.set_xlabel("$b$")
    ax.set_ylabel("$a$")
    zero = float((basin == 0).mean())
    ax.set_title(f"$p={p}$: basin size\n"
                 f"lightest = no $x_0$ converges ({zero*100:.2f}% of the plane)")
    ax.grid(False)
    fig.savefig(f"{OUT}/fig05_basin_p211.png")
    plt.close(fig)
    print(f"fig05_basin_p211.png   (収束0の割合 {zero:.4f}, 平均 {basin.mean():.4f})")


# -----------------------------------------------------------------------------
# 図 6: 逆像の個数の分布
# -----------------------------------------------------------------------------

def fig06():
    from collections import Counter
    ps = [211, 601, 1009, 2003]
    obs = {k: [] for k in range(4)}
    for p in ps:
        inv = inv_table(p)
        tot = Counter()
        step = max(1, p // 25)
        cnt = 0
        for a in range(0, p, step):
            for b in range(0, p, step):
                if (4 * a ** 3 + 27 * b * b) % p == 0:
                    continue                      # 重根を持つ組は対象外
                nxt = next_table(p, a, b, inv)
                # F_p の各点 y について、N(x)=y となる x (零除算点を除く) の個数
                img = Counter(int(v) for v in nxt if v >= 0)
                d = Counter(img[y] for y in range(p))
                for k in range(4):
                    tot[k] += d[k]
                cnt += 1
        n = p * cnt
        for k in range(4):
            obs[k].append(tot[k] / n)
        print(f"  p={p}: {cnt} pairs")

    pred = [1 / 3, 1 / 2, 0, 1 / 6]
    pois = [np.exp(-1), np.exp(-1), np.exp(-1) / 2, np.exp(-1) / 6]
    w, X = 0.26, np.arange(4)
    # 図 1 と同じく、段幅と同じ寸法で描いて縮小せずに貼る。
    fig, ax = plt.subplots(figsize=(3.3, 1.8), layout="constrained")
    ax.bar(X - w, [obs[k][-1] for k in range(4)], w, color=BLUE, label="measured")
    ax.bar(X, pred, w, color=ORANGE, label="predicted")
    ax.bar(X + w, pois, w, color=GRAY, label="random map")
    ax.set_xticks(X)
    ax.set_xticklabels([str(k) for k in range(4)])
    ax.set_xlabel("number of preimages")
    ax.set_ylabel("fraction of points")
    fig.legend(loc="outside upper center", ncol=3, fontsize=7.5, frameon=False)
    fig.savefig(f"{OUT}/fig06_preimage.png", bbox_inches=None)
    plt.close(fig)
    print("fig06_preimage.png  ", {k: round(obs[k][-1], 4) for k in range(4)})


# -----------------------------------------------------------------------------
# 図 7: 並び順のスペクトル検定
#   上:   1 本の軌道の |F_k|
#   左下: 同じ値を並べ替えた列での最大成分 M の分布と実測値
#   右下: 400 本の軌道の q の分布（無作為な並びなら一様）
# 統計量の定義は spectral_test.py と同じ。
# -----------------------------------------------------------------------------

def distinct_orbit(p, a, b, x0):
    #値が重複するか零除算で止まるまでの相異なる値の列。
    seen, xs, x = set(), [], x0
    while x not in seen:
        seen.add(x)
        xs.append(x)
        d = (3 * x * x + a) % p
        if d == 0:
            break
        x = (2 * x * x * x - b) * pow(d, p - 2, p) % p
    return np.array(xs, dtype=np.int64)


def max_component(xs, p):
    F = np.fft.fft(np.exp(2j * np.pi * xs / p))[1:] / len(xs)
    return np.abs(F).max()


def fig07():
    p, a, b, x0 = 2796203, 16297, 31415, 141685
    xs = distinct_orbit(p, a, b, x0)
    n = len(xs)
    F = np.abs(np.fft.fft(np.exp(2j * np.pi * xs / p))[1:]) / n
    m_obs = F.max()
    rng = np.random.default_rng(20261110)
    null = np.array([max_component(rng.permutation(xs), p) for _ in range(1500)])
    q_one = float((null >= m_obs).mean())

    p2 = 1000003
    rng = np.random.default_rng(7)
    qs = []
    while len(qs) < 400:
        a2, b2, y0 = (int(v) for v in rng.integers(1, p2, 3))
        o = distinct_orbit(p2, a2, b2, y0)
        if len(o) < 400:
            continue
        mo = max_component(o, p2)
        cnt = sum(max_component(rng.permutation(o), p2) >= mo for _ in range(300))
        qs.append((cnt + 1) / 301)
    qs = np.array(qs)

    fig = plt.figure(figsize=(10, 6.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1])
    ax = fig.add_subplot(gs[0, :])
    ax.plot(np.arange(1, n), F, lw=0.6, color=BLUE)
    ax.axhline(np.sqrt(np.log(n) / n), color=ORANGE, ls="--", lw=1.4,
               label=r"$\sqrt{\ln N/N}$")
    ax.axhline(1 / np.sqrt(n), color=GRAY, ls=":", lw=1.4, label=r"$1/\sqrt{N}$")
    ax.set_xlabel("frequency index $k$")
    ax.set_ylabel("$|F_k|$")
    ax.set_title(f"(a) one orbit: $p={p}$, $N={n}$, $M={m_obs:.4f}$")
    ax.legend(fontsize=9, loc="upper right")

    ax = fig.add_subplot(gs[1, 0])
    ax.hist(null, bins=40, color=GRAY)
    ax.axvline(m_obs, color=ORANGE, lw=2)
    ax.set_xlabel("$M$ of 1500 shuffled sequences")
    ax.set_ylabel("count")
    ax.set_title(f"(b) shuffled vs. actual (line): $q={q_one:.3f}$")

    ax = fig.add_subplot(gs[1, 1])
    ax.hist(qs, bins=20, range=(0, 1), color=BLUE)
    ax.axhline(len(qs) / 20, color=INK, ls="--", lw=1.2)
    ax.set_xlabel(f"$q$ of each orbit ({len(qs)} orbits, $p={p2}$)")
    ax.set_ylabel("count")
    ax.set_title("(c) distribution of $q$ (dashed: uniform)")
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig07_spectrum.png")
    plt.close(fig)
    print(f"fig07_spectrum.png   N={n}, M={m_obs:.4f}, q={q_one:.3f}, "
          f"400 orbits: q<0.05 in {(qs < 0.05).sum()}")


# -----------------------------------------------------------------------------
# 図 8: 軌道長とサイクル数
# -----------------------------------------------------------------------------

def analyse_map(f, n):
    # (サイクル数, 平均 rho) を厳密に求める。f[x] は 0..n-1。
    rho = np.zeros(n, np.int64)
    state = np.zeros(n, np.int8)
    ncyc = 0
    for s in range(n):
        if state[s]:
            continue
        path, x = [], s
        while state[x] == 0:
            state[x] = 1
            path.append(x)
            x = int(f[x])
        if state[x] == 1:
            ncyc += 1
            i = path.index(x)
            L = len(path) - i
            for j in range(i, len(path)):
                rho[path[j]] = L
            for j in range(i - 1, -1, -1):
                rho[path[j]] = rho[path[j + 1]] + 1
        else:
            base = rho[x]
            for j in range(len(path) - 1, -1, -1):
                base += 1
                rho[path[j]] = base
        for v in path:
            state[v] = 2
    return ncyc, rho.mean()


def newton_on_P1(p, a, b, inv):
    # 射影直線上のニュートン写像。無限遠点を添字 p に置く。
    nxt = next_table(p, a, b, inv)
    return np.append(np.where(nxt < 0, p, nxt), p)


def fig08(p=4001, M=120):
    inv = inv_table(p)
    rng = np.random.default_rng(3)
    NC, NR, RC, RR = [], [], [], []
    for _ in range(M):
        a, b = int(rng.integers(0, p)), int(rng.integers(0, p))
        c, r = analyse_map(newton_on_P1(p, a, b, inv), p + 1)
        NC.append(c)
        NR.append(r / np.sqrt(p + 1))
        c, r = analyse_map(rng.integers(0, p + 1, p + 1), p + 1)
        RC.append(c)
        RR.append(r / np.sqrt(p + 1))

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    ax[0].hist(RR, bins=22, alpha=0.6, color=GRAY, label="uniform random map")
    ax[0].hist(NR, bins=22, alpha=0.7, color=BLUE, label="Newton map")
    ax[0].axvline(np.sqrt(np.pi / 2), color=ORANGE, ls="--",
                  label=r"asymptotic $\sqrt{\pi/2}=1.2533$")
    ax[0].set_xlabel(r"mean orbit length $/\sqrt{n}$")
    ax[0].set_ylabel("count")
    ax[0].set_title("Orbit length")
    ax[0].legend(fontsize=8)

    ax[1].hist(RC, bins=range(0, 16), alpha=0.6, color=GRAY,
               label="uniform random map")
    ax[1].hist(NC, bins=range(0, 16), alpha=0.7, color=BLUE, label="Newton map")
    # 無作為な写像の周期軌道数の期待値は、厳密には sum_k n(n-1)...(n-k+1)/(k n^k)。
    # 漸近式 (1/2) ln n は n が数千程度ではまだ 0.6 本ほど小さい。
    n_pts, term, exact = p + 1, 1.0, 0.0
    for k in range(1, n_pts + 1):
        term *= (n_pts - k + 1) / n_pts
        exact += term / k
        if term < 1e-18:
            break
    ax[1].axvline(exact, color=ORANGE, ls="--",
                  label=f"random map, exact mean {exact:.2f}")
    ax[1].set_xlabel("number of cycles")
    ax[1].set_ylabel("count")
    ax[1].set_title("Cycle count")
    ax[1].legend(fontsize=8)
    fig.suptitle(f"$p={p}$, {M} random choices of $(a,b)$", y=1.02)
    fig.savefig(f"{OUT}/fig08_rho.png")
    plt.close(fig)
    print(f"fig08_rho.png   Newton: rho={np.mean(NR):.4f} cyc={np.mean(NC):.2f} | "
          f"random: rho={np.mean(RR):.4f} cyc={np.mean(RC):.2f}")


if __name__ == "__main__":
    fig01()
    fig02()
    fig06()
    fig07()
    fig08()
    fig03_04_05(211)
    # ↑この211の処理は数分かかります。再現をされる方は
    # 予め十分な時間を確保されることをおすすめします。
    print(f"\n-> {OUT} に保存しました")
