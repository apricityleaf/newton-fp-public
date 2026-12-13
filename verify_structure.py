# 活動実績報告書 2.3 節と 3.1 節の数値を確かめる。
#
#    python verify_structure.py
#
# 1. (a,b) 平面の構造（報告書 2.3 節、p=211、数分かかる）
#    - b -> -b の対称性が全 p^2 = 44521 点で成り立つか
#    - ab != 0 の 44100 点で、値が t = a^3/b^2 だけで決まるか（t は 210 通り）
#    - 軸上の反例: (a,b)=(0,1) と (0,2) で根に到達する初期値の個数（12 と 0）
#    値は make_figures.py と同じ計算（最長軌道長と、根に到達する初期値の個数）。
#
# 2. C++ 実装と Python 実装の照合（報告書 3.1 節）
#    同じフォルダに main.cpp が出力した (p).hdf5 があれば、p <= 97 について
#    全 (a, b, x0) の軌道の値・長さ・状態を Python で計算し直したものと比べる。
#    hdf5 が無い p は飛ばす。

import os
import numpy as np
import make_figures as mf

def check_plane(p=211):
    print(f"[1] (a,b) 平面の構造  p={p}")
    heat, basin = mf.heat_and_basin(p)
    conv = np.rint(basin * p).astype(int)          # 根に到達する初期値の個数

    def same(u, v):
        return (u == v) or (np.isnan(u) and np.isnan(v))

    bad_sym = sum(1 for a in range(p) for b in range(p)
                  if not (same(heat[a, b], heat[a, (-b) % p])
                          and conv[a, b] == conv[a, (-b) % p]))
    print(f"    b -> -b の対称性: {p * p} 点中 不一致 {bad_sym} 件")

    groups = {}
    for a in range(1, p):
        for b in range(1, p):
            t = a ** 3 * pow(b * b, p - 2, p) % p
            groups.setdefault(t, set()).add((heat[a, b], conv[a, b]))
    bad_t = sum(1 for v in groups.values() if len(v) > 1)
    print(f"    t = a^3/b^2 で値が決まるか: {(p - 1) ** 2} 点, t は {len(groups)} 通り,"
          f" 値が揃わない t は {bad_t} 個")

    print(f"    軸上の反例: (0,1) で根に到達する初期値 {conv[0, 1]} 個,"
          f" (0,2) で {conv[0, 2]} 個 （どちらも t=0）")
    return bad_sym == 0 and bad_t == 0

def check_cpp(pmax=97):
    import h5py
    print(f"\n[2] C++ 実装 (main.cpp) と Python 実装の照合  p <= {pmax}")
    code = {"c": 0, "l": 1, "e": 2}
    ok_all, found = True, 0
    here = os.path.dirname(os.path.abspath(__file__))
    for p in range(5, pmax + 1):
        if any(p % d == 0 for d in range(2, int(p ** 0.5) + 1)):
            continue
        path = os.path.join(here, f"{p}.hdf5")
        if not os.path.exists(path):
            continue
        found += 1
        with h5py.File(path, "r") as h:
            data, offset = h["orbit_data"][:], h["offset"][:]
            status = h["status"][:]
        inv = mf.inv_table(p)
        bad = 0
        for a in range(p):
            for b in range(p):
                nxt = mf.next_table(p, a, b, inv)
                for x0 in range(p):
                    seq, st, _, _ = mf.orbit(nxt, x0)
                    i = (a * p + b) * p + x0
                    if (list(data[offset[i]:offset[i + 1]]) != seq
                            or status[a, b, x0] != code[st]):
                        bad += 1
        print(f"    p={p:3d}: {p ** 3:7d} 軌道  不一致 {bad} 件")
        ok_all &= (bad == 0)
    if found == 0:
        print("    (p).hdf5 が見つからないので飛ばしました。run.bat を P_MAX=97 で実行してください。")
    return ok_all

if __name__ == "__main__":
    r1 = check_plane()
    r2 = check_cpp()
    print("\nすべて一致しました。" if (r1 and r2) else "\n不一致があります。")
