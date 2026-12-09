#  python check.py          -> フォルダ内の全 hdf5 を検査
#  python check.py 7 2 3    -> p=7, a=2, b=3 の軌道を全部

import glob
import sys

import h5py
import numpy as np


def load(p):
    with h5py.File(f"{p}.hdf5", "r") as h:
        data = h["orbit_data"][:]
        length = h["length"][:]
        status = h["status"][:]
        period = h["period"][:]
        attrs = dict(h.attrs)
    # length の累積和がそのまま offset になる
    offset = np.zeros(p**3 + 1, np.int64)
    offset[1:] = np.cumsum(length.reshape(-1))
    return data, length, status, period, offset, attrs


def orbit(data, offset, p, a, b, x0):
    i = (a * p + b) * p + x0
    return data[offset[i]:offset[i + 1]]


def verify(p):
    #自己整合性を確認する。ステータスと軌道の中身が食い違っていないか
    data, length, status, period, offset, attrs = load(p)
    problems = []
    if len(data) != attrs["total_steps"]:
        problems.append("total_steps mismatch")
    for a in range(p):
        for b in range(p):
            for x0 in range(p):
                seq = orbit(data, offset, p, a, b, x0)
                st, end = status[a, b, x0], int(seq[-1])
                if st == 0 and (end**3 + a * end + b) % p != 0:
                    problems.append(f"c but not a root at ({a},{b},{x0})")
                if st == 2 and (3 * end**2 + a) % p != 0:
                    problems.append(f"e but f'!=0 at ({a},{b},{x0})")
                if st == 1 and period[a, b, x0] != len(seq) - 1 - list(seq).index(end):
                    problems.append(f"bad period at ({a},{b},{x0})")
    n = p**3
    print(f"p={p:4d}  orbits={n:9d}  steps={len(data):10d}  "
          f"c/l/e = {(status==0).sum():6d}/{(status==1).sum():6d}/{(status==2).sum():6d}"
          f"  {'OK' if not problems else 'NG: ' + problems[0]}")
    return not problems


def show(p, a, b):
    data, length, status, period, offset, _ = load(p)
    name = {0: "c", 1: "l", 2: "e"}
    print(f"p={p}, a={a}, b={b}   f(x) = x^3 + {a}x + {b}")
    for x0 in range(p):
        seq = orbit(data, offset, p, a, b, x0)
        print(f"  x0={x0:3d}  {name[status[a,b,x0]]}  period={period[a,b,x0]:3d}  "
              f"{list(map(int, seq))}")


if __name__ == "__main__":
    if len(sys.argv) == 4:
        show(int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]))
    else:
        files = sorted(glob.glob("*.hdf5"), key=lambda f: int(f[:-5]))
        if not files:
            sys.exit("hdf5 ファイルが見つかりません。先に run.bat を実行してください。")
        if not all(verify(int(f[:-5])) for f in files):
            sys.exit(1)
