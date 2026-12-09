import argparse
import glob
import os

import matplotlib
matplotlib.use("Agg")       # 出力のみ。表示したければ消してください。
import matplotlib.pyplot as plt
import numpy as np

ST_C, ST_L, ST_E = 0, 1, 2
ST_NAME = {ST_C: "c (converged)", ST_L: "l (loop)", ST_E: "e (zero division)"}

class Data:
    def __init__(self, path):
        import h5py
        with h5py.File(path, "r") as h:
            self.p = int(h.attrs["p"])
            self.a = int(h.attrs["a"])
            self.b = int(h.attrs["b"])
            self.next = h["next"][:]
            self.length = h["length"][:]
            self.status = h["status"][:]
            self.period = h["period"][:]
            self.tail = h["tail"][:]
            self.stored = bool(h.attrs.get("orbit_data_stored", 0))
            if self.stored:
                self.data = h["orbit_data"][:]
                self.offset = h["offset"][:]
        self.path = path

    def orbit(self, x0):
        if self.stored:
            return self.data[self.offset[x0]:self.offset[x0 + 1]]
        n = int(self.length[x0])
        out = np.empty(n, np.int64)
        x = x0
        for i in range(n):
            out[i] = x
            if i + 1 < n:            #　0除算で止まる軌道の末尾は next[x] == -1（未定義）ゆえ
                x = int(self.next[x])
        return out

    def summary(self):
        p = self.p
        c = [int((self.status == s).sum()) for s in (ST_C, ST_L, ST_E)]
        print(f"{os.path.basename(self.path)}")
        print(f"  p = {p},  f(x) = x^3 + {self.a}x + {self.b}")
        print(f"  軌道データ: {'保存済み' if self.stored else 'next 表から復元'}")
        print(f"  収束 {c[0]} / ループ {c[1]} / 0除算 {c[2]}   (合計 {p})")
        ok = self.status != ST_E
        if ok.any():
            per = self.period[self.status == ST_L]
            print(f"  軌道長: 平均 {self.length[ok].mean():.2f}  最大 {self.length[ok].max()}"
                  f"   (1.22*sqrt(p) = {1.22 * np.sqrt(p):.2f})")
            if len(per):
                u = np.unique(per)
                print(f"  周期: {len(u)} 種類  最大 {per.max()}  "
                      f"最頻 {np.bincount(per).argmax()}")


# -----------------------------------------------------------------------------
# 軌道の選択
# -----------------------------------------------------------------------------

def pick_x0(d, metric, include_e):
    if metric == "transient":
        score = d.tail.astype(np.int64)
    else:                                   # "total"
        score = d.length.astype(np.int64)
    mask = np.ones(d.p, bool) if include_e else (d.status != ST_E)
    if not mask.any():
        raise SystemExit("すべての x0 が 0除算でした。--include-e を試してください。")
    s = np.where(mask, score, -1)
    best = s.max()
    ties = np.flatnonzero(s == best)
    return int(ties[0]), int(best), len(ties)


# -----------------------------------------------------------------------------
# スペクトル
# -----------------------------------------------------------------------------

def analyze(d, x0, metric, ties):
    p = d.p
    seq = np.asarray(d.orbit(x0), np.int64)
    n = len(seq)
    st, mu, lam = int(d.status[x0]), int(d.tail[x0]), int(d.period[x0])

    print(f"\n--- 選ばれた軌道 ---")
    print(f"  x0 = {x0}   ({metric} が最大、同点 {ties} 個)")
    print(f"  status = {ST_NAME[st]},  mu (落ち着くまで) = {mu},  lambda (周期) = {lam}")
    print(f"  長さ n = {n}")
    if n <= 60:
        print(f"  数列: {list(map(int, seq))}")
    else:
        head = ", ".join(str(int(v)) for v in seq[:12])
        tail = ", ".join(str(int(v)) for v in seq[-6:])
        print(f"  数列: [{head}, ..., {tail}]")

    x = seq.astype(float)

    # 方式A: 値をそのまま実数とみなす
    #        注意点はanalyze.pyを参照ください
    Fa = np.abs(np.fft.rfft(x - x.mean()))
    fa = np.fft.rfftfreq(n)

    # 方式B: 加法指標 exp(2*pi*i*x/p) に写してから変換
    z = np.exp(2j * np.pi * x / p)
    Fb = np.abs(np.fft.fftshift(np.fft.fft(z))) / n
    fb = np.fft.fftshift(np.fft.fftfreq(n))

    # 位相がランダムなら大きさ1の複素数をn個足した和は
    # sqrt(n) 程度（nで割るので 1/sqrt(n)）
    level = 1.0 / np.sqrt(n)
    nz = Fb[np.abs(fb) > 1e-12]              # 直流成分は除いて比べる ∵ ゼロピーク避ける
    print(f"\n--- スペクトル（方式B）---")
    if len(nz) == 0:
        print(f"  n = {n} は短すぎてスペクトルがありません（直流成分だけ）。")
    else:
        print(f"  平均 |X|/n = {nz.mean():.4f}   最大 = {nz.max():.4f}")
        print(f"  白色雑音の目安 1/sqrt(n) = {level:.4f}")
        base = np.sqrt(np.log(len(nz)))
        print(f"  最大/目安 = {nz.max() / level:.2f}   "
              f"(無作為な列でも最大値は sqrt(ln n) = {base:.2f} 倍程度になる。"
              f"厳密な判定は spectral_test.py の並べ替え検定で行う)")
    if n < 16:
        print(f"  [注意] n={n} は短すぎて周波数分解能がほとんどありません。"
              f"スペクトルを議論するなら p を大きくしてください。")

    fig, ax = plt.subplots(3, 1, figsize=(10, 9))

    ax[0].plot(seq, "o-", lw=1.0, ms=3.5, color="#1D9E75")
    if st == ST_L and mu >= 0:
        ax[0].axvspan(mu, n - 1, color="#EF9F27", alpha=0.25,
                      label=f"cycle (period {lam})")
        ax[0].legend(loc="upper right", fontsize=9)
    ax[0].set_title(f"p={p}, a={d.a}, b={d.b}, x0={x0}  |  "
                    f"n={n}, transient={mu}, period={lam}")
    ax[0].set_xlabel("step")
    ax[0].set_ylabel("value in F_p")
    ax[0].set_ylim(-0.02 * p, 1.02 * p)
    ax[0].grid(alpha=0.3)

    style = dict(basefmt=" ", markerfmt=".") if n > 200 else dict(basefmt=" ")
    ax[1].stem(fa, Fa, **style)
    ax[1].set_title("A: FFT of raw residues (mean removed)  -- distorted by the p-1/0 cliff")
    ax[1].set_xlabel("frequency [cycles/step]")
    ax[1].set_ylabel("|X|")
    ax[1].grid(alpha=0.3)

    ax[2].stem(fb, Fb, **style)
    ax[2].axhline(level, color="#7B5EA7", ls=":", lw=1.2,
                  label=f"1/sqrt(n) = {level:.3f}")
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
    out = f"orbit_p{p}a{d.a}b{d.b}_x{x0}.png"
    fig.savefig(out, dpi=130)
    print(f"\n  -> {out} を保存しました")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file", nargs="?", help="p{p}a{a}b{b}.h5")
    ap.add_argument("--metric", choices=["total", "transient"], default="total",
                    help="total = 過渡部+周期部（既定）, transient = 過渡部だけ")
    ap.add_argument("--x0", type=int, default=None, help="x0 を直接指定する")
    ap.add_argument("--include-e", action="store_true",
                    help="0除算で止まった軌道も候補に含める")
    args = ap.parse_args()

    path = args.file
    if path is None:
        cand = glob.glob("p*a*b*.h5")
        if not cand:
            raise SystemExit("p{p}a{a}b{b}.h5 が見つかりません。")
        # 直前に生成したファイル
        path = max(cand, key=os.path.getmtime)
        print(f"（ファイル未指定なので最新の {path} を使います）")

    d = Data(path)
    d.summary()

    if args.x0 is not None:
        x0, ties = args.x0, 1
        if not (0 <= x0 < d.p):
            raise SystemExit(f"x0 は 0 以上 {d.p-1} 以下にしてください。")
    else:
        x0, _, ties = pick_x0(d, args.metric, args.include_e)

    analyze(d, x0, args.metric, ties)


if __name__ == "__main__":
    main()
