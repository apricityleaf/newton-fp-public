// 1 組の (p, a, b) を指定して、x0 = 0 .. p-1 のすべての軌道を調べ、
// "p{p}a{a}b{b}.h5" に保存する。大きい p を狙う用。
//
// 使い方:
//     newton_ab              -> 対話的に p, a, b を聞く
//     newton_ab 1009 3 7     -> 引数で渡す
//
// 出力スキーマ:
//   next    (p,)   int32 : N(x)。f'(x)=0 なら -1
//   length  (p,)   int32 : x0 から始めた軌道の長さ
//   status  (p,)   uint8 : 0=収束(c), 1=ループ(l), 2=0除算(e)
//   period  (p,)   int32 : 周期長。収束なら 1、0除算なら 0
//   tail    (p,)   int32 : 周期に入るまでの歩数 mu。0除算なら -1
//   orbit_data (総ステップ,) int32 + offset (p+1,) int64
//       ... 総ステップ数が MAX_ORBIT_STEPS 以下のときだけ保存する。
//           無くても next から瞬時に復元できるので Python 側は両対応。
//
// 軌道の末尾の規約（既存のプログラムと同じ）:
//   status=l のときだけ最後の要素が既出値の再掲になり、同じ値が 2 回現れる。
//   相異なる値の個数は l なら length-1、それ以外は length。
//
// ビルド:
//   g++ -O2 -std=c++17 -o newton_ab newton_ab.cpp -lhdf5
//   cl /EHsc /O2 /utf-8 /std:c++17 /DH5_BUILT_AS_DYNAMIC_LIB newton_ab.cpp ^
//      /I"%HDF5_DIR%\include" /link /LIBPATH:"%HDF5_DIR%\lib" hdf5.lib
// -----------------------------------------------------------------------------

#include <hdf5.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <string>
#include <vector>

// =============================================================================
// 設定
// =============================================================================

// 軌道そのものを保存する上限。超えたら next 表だけ保存する。
// 総ステップ数はおよそ p * 1.22 * sqrt(p) なので、
//   p=100003 -> 3.9e7 (約 150 MB),  p=1000003 -> 1.2e9 (約 4.9 GB)。
static const long long MAX_ORBIT_STEPS = 100000000LL;   // 1e8 ≒ 400 MB

static const int GZIP_LEVEL = 1;

// p の上限。値を int32 に入れるため、また p*p が int64 に収まるようにするため。
static const long long P_LIMIT = 2147483647LL;  // 2^31-1。

// =============================================================================

static const uint8_t ST_CONVERGE = 0;   // c
static const uint8_t ST_LOOP     = 1;   // l
static const uint8_t ST_ERROR    = 2;   // e

// -----------------------------------------------------------------------------
// HDF5 ヘルパ
// -----------------------------------------------------------------------------

static void check(herr_t st, const char* what) {
    if (st < 0) { std::fprintf(stderr, "HDF5 error: %s\n", what); std::exit(1); }
}
static void check_id(hid_t id, const char* what) {
    if (id < 0) { std::fprintf(stderr, "HDF5 error: %s\n", what); std::exit(1); }
}

static void write_i64_attr(hid_t loc, const char* name, long long v) {
    hid_t s = H5Screate(H5S_SCALAR);
    hid_t a = H5Acreate2(loc, name, H5T_STD_I64LE, s, H5P_DEFAULT, H5P_DEFAULT);
    check_id(a, name);
    check(H5Awrite(a, H5T_NATIVE_LLONG, &v), name);
    H5Aclose(a); H5Sclose(s);
}

static void write_str_attr(hid_t loc, const char* name, const std::string& v) {
    hid_t t = H5Tcopy(H5T_C_S1);
    check(H5Tset_size(t, v.size() + 1), name);        // +1 は NUL 終端ぶん
    check(H5Tset_strpad(t, H5T_STR_NULLTERM), name);
    hid_t s = H5Screate(H5S_SCALAR);
    hid_t a = H5Acreate2(loc, name, t, s, H5P_DEFAULT, H5P_DEFAULT);
    check_id(a, name);
    check(H5Awrite(a, t, v.c_str()), name);
    H5Aclose(a); H5Sclose(s); H5Tclose(t);
}

// 固定長 1 次元データセットを作って一気に書く
static void write_1d(hid_t file, const char* name, hid_t ftype, hid_t mtype,
                     const void* buf, long long n) {
    hsize_t dims[1]  = {(hsize_t)n};
    hsize_t chunk[1] = {(hsize_t)(n < 65536 ? n : 65536)};
    hid_t space = H5Screate_simple(1, dims, NULL);
    hid_t dcpl  = H5Pcreate(H5P_DATASET_CREATE);
    if (n > 0) {
        check(H5Pset_chunk(dcpl, 1, chunk), "chunk");
        check(H5Pset_shuffle(dcpl), "shuffle");
        check(H5Pset_deflate(dcpl, GZIP_LEVEL), "deflate");
    }
    hid_t ds = H5Dcreate2(file, name, ftype, space, H5P_DEFAULT, dcpl, H5P_DEFAULT);
    check_id(ds, name);
    if (n > 0) check(H5Dwrite(ds, mtype, H5S_ALL, H5S_ALL, H5P_DEFAULT, buf), name);
    H5Dclose(ds); H5Pclose(dcpl); H5Sclose(space);
}

// -----------------------------------------------------------------------------
// 数論
// -----------------------------------------------------------------------------

static long long powmod(long long b, long long e, long long m) {
    long long r = 1; b %= m;
    while (e > 0) {
        if (e & 1) r = r * b % m;
        b = b * b % m;
        e >>= 1;
    }
    return r;
}

// p < 2^31 ならこの底で決定的
static bool is_prime(long long n) {
    if (n < 2) return false;
    for (long long q : {2LL, 3LL, 5LL, 7LL, 11LL, 13LL, 17LL, 19LL, 23LL, 29LL, 31LL, 37LL}) {
        if (n % q == 0) return n == q;
    }
    long long d = n - 1; int s = 0;
    while ((d & 1) == 0) { d >>= 1; ++s; }
    for (long long base : {2LL, 3LL, 5LL, 7LL, 11LL, 13LL, 17LL, 19LL, 23LL, 29LL, 31LL, 37LL}) {
        long long x = powmod(base, d, n);
        if (x == 1 || x == n - 1) continue;
        bool ok = false;
        for (int i = 1; i < s; ++i) {
            x = x * x % n;
            if (x == n - 1) { ok = true; break; }
        }
        if (!ok) return false;
    }
    return true;
}

// inv[i] * i ≡ 1 (mod p) を O(p) で作る
static std::vector<int32_t> inverse_table(long long p) {
    std::vector<int32_t> inv((size_t)p, 0);
    if (p >= 2) inv[1] = 1;
    for (long long i = 2; i < p; ++i) {
        inv[(size_t)i] = (int32_t)((p - (p / i) * inv[(size_t)(p % i)] % p) % p);
    }
    return inv;
}

// -----------------------------------------------------------------------------
// 本体
// -----------------------------------------------------------------------------

int main(int argc, char** argv) {
    long long p, a, b;

    if (argc >= 4) {
        p = std::atoll(argv[1]);
        a = std::atoll(argv[2]);
        b = std::atoll(argv[3]);
    } else {
        std::printf("p = ");  if (std::scanf("%lld", &p) != 1) return 1;
        std::printf("a = ");  if (std::scanf("%lld", &a) != 1) return 1;
        std::printf("b = ");  if (std::scanf("%lld", &b) != 1) return 1;
    }

    if (p < 2 || p > P_LIMIT) {
        std::fprintf(stderr, "p は 2 以上 %lld 以下にしてください。\n", P_LIMIT);
        return 1;
    }
    if (!is_prime(p)) {
        std::fprintf(stderr, "p = %lld は素数ではありません。\n", p);
        return 1;
    }
    a = ((a % p) + p) % p;          // 負の値でも受け付ける
    b = ((b % p) + p) % p;

    std::printf("p = %lld,  f(x) = x^3 + %lld x + %lld\n", p, a, b);
    if (a == 0 && b == 0) {
        std::printf("  [注意] a=b=0 は N(x) = (2/3)x という単なる掛け算に退化します。\n");
    }

    // --- next 表を作る（ここだけ逆元が要る）---
    std::printf("  next 表を作成中 ...\n"); std::fflush(stdout);
    const std::vector<int32_t> inv = inverse_table(p);
    std::vector<int32_t> nxt((size_t)p);
    long long n_err = 0;
    for (long long x = 0; x < p; ++x) {
        long long xx  = x * x % p;
        long long den = (3 * xx + a) % p;
        if (den == 0) { nxt[(size_t)x] = -1; ++n_err; continue; }
        long long x3  = xx * x % p;
        long long num = ((2 * x3 - b) % p + p) % p;
        nxt[(size_t)x] = (int32_t)(num * inv[(size_t)den] % p);
    }
    std::printf("  f'(x)=0 となる点: %lld 個\n", n_err);

    // --- 第 1 パス: 各 x0 の長さ・状態・周期を求める ---
    std::printf("  軌道を走査中 ...\n"); std::fflush(stdout);
    std::vector<int32_t> length((size_t)p), period((size_t)p), tail((size_t)p);
    std::vector<uint8_t> status((size_t)p);
    // 訪問済み判定。x0 をそのまま「何番目の軌道か」の刻印に使う。
    std::vector<int32_t> stamp((size_t)p, -1), pos((size_t)p, 0);

    long long total_steps = 0;
    long long cnt[3] = {0, 0, 0};
    long long best_len = -1, best_x0 = -1;

    for (long long x0 = 0; x0 < p; ++x0) {
        long long x = x0, n = 0;
        for (;;) {
            if (stamp[(size_t)x] == (int32_t)x0) {          // 既出 -> ループ確定
                length[(size_t)x0] = (int32_t)(n + 1);      // 重複した値も 1 個数える
                tail[(size_t)x0]   = pos[(size_t)x];
                period[(size_t)x0] = (int32_t)(n - pos[(size_t)x]);
                status[(size_t)x0] = ST_LOOP;
                break;
            }
            stamp[(size_t)x] = (int32_t)x0;
            pos[(size_t)x]   = (int32_t)n;
            ++n;

            long long nx = nxt[(size_t)x];
            if (nx < 0) {                                   // f'(x)=0 で詰み
                length[(size_t)x0] = (int32_t)n;
                tail[(size_t)x0]   = -1;
                period[(size_t)x0] = 0;
                status[(size_t)x0] = ST_ERROR;
                break;
            }
            if (nx == x) {                                  // 不動点 = f の根
                length[(size_t)x0] = (int32_t)n;
                tail[(size_t)x0]   = (int32_t)(n - 1);
                period[(size_t)x0] = 1;
                status[(size_t)x0] = ST_CONVERGE;
                break;
            }
            x = nx;
        }
        total_steps += length[(size_t)x0];
        ++cnt[status[(size_t)x0]];
        if (length[(size_t)x0] > best_len) {
            best_len = length[(size_t)x0];
            best_x0  = x0;
        }
    }

    std::printf("  収束 %lld / ループ %lld / 0除算 %lld\n", cnt[0], cnt[1], cnt[2]);
    std::printf("  総ステップ %lld,  最長 %lld (x0=%lld)\n",
                total_steps, best_len, best_x0);

    // --- ファイル作成 ---
    char filename[128];
    std::snprintf(filename, sizeof(filename), "p%llda%lldb%lld.h5",
                  (long long)p, (long long)a, (long long)b);
    hid_t file = H5Fcreate(filename, H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);
    check_id(file, filename);

    write_i64_attr(file, "p", p);
    write_i64_attr(file, "a", a);
    write_i64_attr(file, "b", b);
    write_i64_attr(file, "total_steps", total_steps);
    write_i64_attr(file, "longest_x0", best_x0);
    write_i64_attr(file, "longest_length", best_len);
    write_str_attr(file, "formula", "N(x) = (2x^3 - b) / (3x^2 + a) mod p");
    write_str_attr(file, "status_codes", "0=c,1=l,2=e");
    write_str_attr(file, "orbit_convention",
                   "loop orbits repeat their entry value as the last element; "
                   "distinct values = length-1 for status=l, length otherwise");
    write_str_attr(file, "next_sentinel", "next[x] = -1 means f'(x) = 0");
    write_str_attr(file, "code_version", "1.0");
    {
        std::time_t t = std::time(NULL);
        char stamp_s[32];
        std::strftime(stamp_s, sizeof(stamp_s), "%Y-%m-%dT%H:%M:%S", std::gmtime(&t));
        write_str_attr(file, "created", stamp_s);
    }

    write_1d(file, "next",   H5T_STD_I32LE, H5T_NATIVE_INT32,  nxt.data(),    p);
    write_1d(file, "length", H5T_STD_I32LE, H5T_NATIVE_INT32,  length.data(), p);
    write_1d(file, "period", H5T_STD_I32LE, H5T_NATIVE_INT32,  period.data(), p);
    write_1d(file, "tail",   H5T_STD_I32LE, H5T_NATIVE_INT32,  tail.data(),   p);
    write_1d(file, "status", H5T_STD_U8LE,  H5T_NATIVE_UINT8,  status.data(), p);

    // --- 第 2 パス: 軌道そのもの（小さいときだけ）---
    const bool store = (total_steps <= MAX_ORBIT_STEPS);
    write_i64_attr(file, "orbit_data_stored", store ? 1 : 0);

    if (store) {
        std::printf("  軌道を保存中 (%lld ステップ, 約 %.1f MB) ...\n",
                    total_steps, total_steps * 4.0 / 1e6);
        std::fflush(stdout);
        std::vector<int32_t> data((size_t)total_steps);
        std::vector<int64_t> offset((size_t)p + 1, 0);
        long long k = 0;
        for (long long x0 = 0; x0 < p; ++x0) {
            offset[(size_t)x0] = k;
            long long x = x0;
            const long long len = length[(size_t)x0];
            for (long long i = 0; i < len; ++i) {
                data[(size_t)k++] = (int32_t)x;
                if (i + 1 < len) x = nxt[(size_t)x];   // 最後の要素の先は見ない
            }
        }
        offset[(size_t)p] = k;
        write_1d(file, "orbit_data", H5T_STD_I32LE, H5T_NATIVE_INT32,
                 data.data(), total_steps);
        write_1d(file, "offset", H5T_STD_I64LE, H5T_NATIVE_INT64,
                 offset.data(), p + 1);
    } else {
        std::printf("  軌道は保存しません（%lld ステップ > 上限 %lld）。\n",
                    total_steps, MAX_ORBIT_STEPS);
        std::printf("  next 表から復元できるので解析には支障ありません。\n");
    }

    H5Fclose(file);
    std::printf("  -> %s を書き出しました\n", filename);
    return 0;
}
