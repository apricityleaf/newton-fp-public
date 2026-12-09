// N(x) = (2x^3 - b) / (3x^2 + a) 
// p ごとに "(p).hdf5" として書き出す。
//
// 出力スキーマ (Python / MATLAB の両方から読める素直な数値配列のみ):
//   orbit_data (総ステップ数,) int16 : 全軌道を連結したもの
//   offset     (p^3 + 1,)     int64 : 軌道 i は orbit_data[offset[i] .. offset[i+1])
//   length     (p, p, p)       int16 : 各軌道の長さ（= offset の階差）
//   status     (p, p, p)       uint8 : 0=収束(c), 1=ループ(l), 2=0除算(e)
//   period     (p, p, p)       int16 : 周期長。収束なら 1、0除算なら 0
//   添字は [a][b][x0]、直列化順は (a*p + b)*p + x0
//
// <軌道の末尾に関する規約>:
//   status=l （ループ）のときだけ、軌道の最後の要素は既出の値の再掲であり、
//   同じ値が 2 回現れる。例: [1, 3, 2, 6, 4, 5, 1] は長さ 7 で、末尾の 1 は
//   先頭の 1 と同じものを「ここへ戻る」ことを示すために再度記録している。
//   したがって相異なる値の個数は length - 1 になる。
//   周期の開始位置は seq.index(seq.back())、周期長 period はその差。
//   status=c / status=e では末尾の重複は起きず、相異なる値の個数は length。
//
// ビルド (run.bat 参照):
//   MSVC : cl /EHsc /O2 main.cpp /I"%HDF5_DIR%\include" /link /LIBPATH:"%HDF5_DIR%\lib" hdf5.lib
//   MinGW: g++ -O2 -o main.exe main.cpp -lhdf5
// -----------------------------------------------------------------------------

#include <hdf5.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <string>
#include <vector>

// =============================================================================
// 設定
// =============================================================================

// この値以下の素数すべてについてファイルを生成する。
// 下記の PRIMES 表にある値 (最大 499) まで指定可。
// それ以上は PRIMES を増やせば実行できますが、
// 非常に計算能力の高いコンピュータでない場合は強く非推奨です。
// 実測しましたが、何日待っても計算が終わりません。
static const int P_MAX = 13;

// gzip の圧縮レベル。1 は 4 に比べて書き込みが約 40% 速く、サイズ増は約 6%
// 大きい p を回すときは 1 のままが有利。
static const int GZIP_LEVEL = 1;

// =============================================================================

// 1009 以下の素数 169 個。
static const int PRIMES[] = {
    2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37,
    41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89,
    97, 101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151,
    157, 163, 167, 173, 179, 181, 191, 193, 197, 199, 211, 223,
    227, 229, 233, 239, 241, 251, 257, 263, 269, 271, 277, 281,
    283, 293, 307, 311, 313, 317, 331, 337, 347, 349, 353, 359,
    367, 373, 379, 383, 389, 397, 401, 409, 419, 421, 431, 433,
    439, 443, 449, 457, 461, 463, 467, 479, 487, 491, 499, 503,
    509, 521, 523, 541, 547, 557, 563, 569, 571, 577, 587, 593,
    599, 601, 607, 613, 617, 619, 631, 641, 643, 647, 653, 659,
    661, 673, 677, 683, 691, 701, 709, 719, 727, 733, 739, 743,
    751, 757, 761, 769, 773, 787, 797, 809, 811, 821, 823, 827,
    829, 839, 853, 857, 859, 863, 877, 881, 883, 887, 907, 911,
    919, 929, 937, 941, 947, 953, 967, 971, 977, 983, 991, 997,
    1009,
};
static const int N_PRIMES = sizeof(PRIMES) / sizeof(PRIMES[0]);

// ステータス符号 (Python 側と一致させること)
static const uint8_t ST_CONVERGE = 0;  // c
static const uint8_t ST_LOOP     = 1;  // l
static const uint8_t ST_ERROR    = 2;  // e (0 除算)

// orbit_data をこの要素数ためたらファイルに追記する。
// p=499 でも軌道全体は数 GB になるため、メモリに全部は載せない。
static const size_t FLUSH_ELEMS = 1u << 20;  // 約 2 MB

// -----------------------------------------------------------------------------
// HDF5 の細かい呼び出しをまとめるヘルパ
// -----------------------------------------------------------------------------

// 失敗を握りつぶすと壊れたファイルが黙って残るので、その場で落とす。
static void check(herr_t status, const char* what) {
    if (status < 0) {
        std::fprintf(stderr, "HDF5 error: %s\n", what);
        std::exit(1);
    }
}
static void check_id(hid_t id, const char* what) {
    if (id < 0) {
        std::fprintf(stderr, "HDF5 error: %s\n", what);
        std::exit(1);
    }
}

static void write_int_attr(hid_t loc, const char* name, int value) {
    hid_t space = H5Screate(H5S_SCALAR);
    hid_t attr  = H5Acreate2(loc, name, H5T_STD_I32LE, space,
                             H5P_DEFAULT, H5P_DEFAULT);
    check_id(attr, name);
    check(H5Awrite(attr, H5T_NATIVE_INT, &value), name);
    H5Aclose(attr);
    H5Sclose(space);
}

// total_steps は p=499 で約 34 億に達し int32 では溢れるため 64 bit で持つ。
static void write_i64_attr(hid_t loc, const char* name, long long value) {
    hid_t space = H5Screate(H5S_SCALAR);
    hid_t attr  = H5Acreate2(loc, name, H5T_STD_I64LE, space,
                             H5P_DEFAULT, H5P_DEFAULT);
    check_id(attr, name);
    check(H5Awrite(attr, H5T_NATIVE_LLONG, &value), name);
    H5Aclose(attr);
    H5Sclose(space);
}

static void write_str_attr(hid_t loc, const char* name, const std::string& value) {
    hid_t type = H5Tcopy(H5T_C_S1);
    // H5T_STR_NULLTERM ではサイズに NUL 終端の 1 バイトを含める必要がある。
    // value.size() だけだと終端が書かれず、H5Tget_size() ぶんだけ確保して
    // C 文字列として読む処理がバッファ外を読む。
    check(H5Tset_size(type, value.size() + 1), name);
    check(H5Tset_strpad(type, H5T_STR_NULLTERM), name);
    hid_t space = H5Screate(H5S_SCALAR);
    hid_t attr  = H5Acreate2(loc, name, type, space, H5P_DEFAULT, H5P_DEFAULT);
    check_id(attr, name);
    check(H5Awrite(attr, type, value.c_str()), name);
    H5Aclose(attr);
    H5Sclose(space);
    H5Tclose(type);
}

// (p,p,p) の 3 次元データセットを chunk + gzip 付きで作る。
// chunk を [1][p][p] にしてあるので、a 単位のスラブ書き込みと一致する。
static hid_t create_3d(hid_t file, const char* name, hid_t file_type, int p) {
    hsize_t dims[3]  = {(hsize_t)p, (hsize_t)p, (hsize_t)p};
    hsize_t chunk[3] = {1, (hsize_t)p, (hsize_t)p};
    hid_t space = H5Screate_simple(3, dims, NULL);
    hid_t dcpl  = H5Pcreate(H5P_DATASET_CREATE);
    check(H5Pset_chunk(dcpl, 3, chunk), "set_chunk");
    // shuffle はバイト順を並べ替えて gzip の効きを良くする。実測で length -21%,
    // orbit_data -14%, offset -27%。可逆なので読み出し側は何も意識しなくてよい。
    check(H5Pset_shuffle(dcpl), "shuffle");
    check(H5Pset_deflate(dcpl, GZIP_LEVEL), "deflate");
    hid_t ds = H5Dcreate2(file, name, file_type, space,
                          H5P_DEFAULT, dcpl, H5P_DEFAULT);
    check_id(ds, name);
    H5Pclose(dcpl);
    H5Sclose(space);
    return ds;
}

// 3 次元データセットの a 番目のスラブ [a][*][*] を書く。
static void write_slab(hid_t ds, hid_t mem_type, int a, int p, const void* buf) {
    hsize_t start[3] = {(hsize_t)a, 0, 0};
    hsize_t count[3] = {1, (hsize_t)p, (hsize_t)p};
    hid_t fspace = H5Dget_space(ds);
    check(H5Sselect_hyperslab(fspace, H5S_SELECT_SET, start, NULL, count, NULL),
          "select_hyperslab");
    hid_t mspace = H5Screate_simple(3, count, NULL);
    check(H5Dwrite(ds, mem_type, mspace, fspace, H5P_DEFAULT, buf), "write slab");
    H5Sclose(mspace);
    H5Sclose(fspace);
}

// 伸長可能な 1 次元データセットの末尾に追記する。
static void append_1d(hid_t ds, const std::vector<int16_t>& buf, hsize_t& cursor) {
    if (buf.empty()) return;
    hsize_t new_size[1] = {cursor + buf.size()};
    check(H5Dset_extent(ds, new_size), "set_extent");

    hid_t fspace = H5Dget_space(ds);
    hsize_t start[1] = {cursor};
    hsize_t count[1] = {buf.size()};
    check(H5Sselect_hyperslab(fspace, H5S_SELECT_SET, start, NULL, count, NULL),
          "select_hyperslab 1d");
    hid_t mspace = H5Screate_simple(1, count, NULL);
    check(H5Dwrite(ds, H5T_NATIVE_INT16, mspace, fspace, H5P_DEFAULT, buf.data()),
          "append");
    H5Sclose(mspace);
    H5Sclose(fspace);
    cursor += buf.size();
}

// -----------------------------------------------------------------------------
// 数論部分
// -----------------------------------------------------------------------------

// mod p の逆元表。inv[v] は v*inv[v] = 1 を満たす。inv[0] は未定義なので触らない。
// p が素数であることを使った漸化式で O(p) で作る。
static std::vector<long long> inverse_table(int p) {
    std::vector<long long> inv(p, 0);
    if (p >= 2) inv[1] = 1;
    for (int i = 2; i < p; ++i) {
        inv[i] = (p - (p / i) * inv[p % i] % p) % p;
    }
    return inv;
}

// -----------------------------------------------------------------------------
// 本体
// -----------------------------------------------------------------------------

static void generate(int p) {
    // 軌道の値は int16 で保存するので p-1 <= 32767 でなければ静かに壊れる。
    if (p > 32768) {
        std::fprintf(stderr,
                     "p=%d: orbit values do not fit in int16 (max p = 32768).\n", p);
        std::exit(1);
    }

    char filename[64];
    std::snprintf(filename, sizeof(filename), "%d.hdf5", p);

    hid_t file = H5Fcreate(filename, H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);
    check_id(file, filename);

    // --- 属性 ---
    write_int_attr(file, "p", p);
    write_str_attr(file, "index_order", "(a*p+b)*p+x0");
    write_str_attr(file, "status_codes", "0=c,1=l,2=e");
    write_str_attr(file, "orbit_convention",
                   "loop orbits repeat their entry value as the last element; "
                   "distinct values = length-1 for status=l, length otherwise");
    write_str_attr(file, "indexing",
                   "orbit i = orbit_data[offset[i]:offset[i+1]], i=(a*p+b)*p+x0");
    write_str_attr(file, "formula", "N(x) = (2x^3 - b) / (3x^2 + a) mod p");
    write_str_attr(file, "code_version", "1.0");
    {
        std::time_t t = std::time(NULL);
        char stamp[32];
        std::strftime(stamp, sizeof(stamp), "%Y-%m-%dT%H:%M:%S", std::gmtime(&t));
        write_str_attr(file, "created", stamp);
    }

    // --- データセット ---
    // offset は length の累積和なので原理的には冗長。それでも保存するのは、
    // MATLAB の整数演算が飽和するため cumsum(length) を int16/int32 のまま
    // 計算すると静かに壊れるから（p=499 では総ステップ数が int32 も超える）。
    // shuffle+gzip 込みで増加は +8% 程度に収まる。
    hsize_t fdims[1] = {(hsize_t)p * p * p + 1};
    hsize_t fchunk[1] = {(hsize_t)p * p};
    hid_t fspace_off = H5Screate_simple(1, fdims, NULL);
    hid_t fdcpl = H5Pcreate(H5P_DATASET_CREATE);
    check(H5Pset_chunk(fdcpl, 1, fchunk), "offset chunk");
    check(H5Pset_shuffle(fdcpl), "offset shuffle");
    check(H5Pset_deflate(fdcpl, GZIP_LEVEL), "offset deflate");
    hid_t ds_off = H5Dcreate2(file, "offset", H5T_STD_I64LE, fspace_off,
                              H5P_DEFAULT, fdcpl, H5P_DEFAULT);
    check_id(ds_off, "offset");
    H5Pclose(fdcpl);
    H5Sclose(fspace_off);

    hid_t ds_len = create_3d(file, "length", H5T_STD_I16LE, p);
    hid_t ds_st  = create_3d(file, "status", H5T_STD_U8LE,  p);
    hid_t ds_per = create_3d(file, "period", H5T_STD_I16LE, p);

    hsize_t odims[1]  = {0};
    hsize_t omax[1]   = {H5S_UNLIMITED};
    hsize_t ochunk[1] = {1u << 16};
    hid_t ospace = H5Screate_simple(1, odims, omax);
    hid_t odcpl  = H5Pcreate(H5P_DATASET_CREATE);
    check(H5Pset_chunk(odcpl, 1, ochunk), "orbit chunk");
    check(H5Pset_shuffle(odcpl), "orbit shuffle");
    check(H5Pset_deflate(odcpl, GZIP_LEVEL), "orbit deflate");
    hid_t ds_orb = H5Dcreate2(file, "orbit_data", H5T_STD_I16LE, ospace,
                              H5P_DEFAULT, odcpl, H5P_DEFAULT);
    check_id(ds_orb, "orbit_data");
    H5Pclose(odcpl);
    H5Sclose(ospace);

    // --- 計算 ---
    const std::vector<long long> inv = inverse_table(p);

    // 共有カウンタ。更新はすべて omp ordered の中でのみ行うので競合しない。
    int64_t running = 0;                 // orbit_data 内の現在の書き込み位置
    hsize_t cursor = 0;
    unsigned long long total_steps = 0;

    // 並列化は a のスラブ単位。計算はスレッドごとに独立に行い、
    // HDF5 への書き込みだけを omp ordered で a の昇順に直列化する。
    // これにより orbit_data の連結順と offset が単一スレッド版と完全に一致する。
    // HDF5 のシリアル版はスレッドセーフではないため、この直列化は必須。
#ifdef _OPENMP
#pragma omp parallel
#endif
    {
        // ---- ここから下はすべてスレッドローカル ----
        std::vector<int16_t> obuf;                    // a スラブ 1 枚ぶんの軌道
        std::vector<int64_t> off_slab((size_t)p * p);
        std::vector<int16_t> len_slab((size_t)p * p);
        std::vector<int16_t> per_slab((size_t)p * p);
        std::vector<uint8_t> st_slab((size_t)p * p);

        // 訪問済み判定。軌道ごとに配列を消すと O(p) かかるので、
        // 「何番目の軌道で訪れたか」を記録して比較するだけにする。
        std::vector<long long> seen_stamp(p, -1);
        std::vector<int> seen_pos(p, 0);
        long long stamp = 0;

#ifdef _OPENMP
#pragma omp for ordered schedule(static, 1)
#endif
        for (int a = 0; a < p; ++a) {
            obuf.clear();

            for (int b = 0; b < p; ++b) {
                for (int x0 = 0; x0 < p; ++x0) {
                    ++stamp;
                    const size_t start = obuf.size();
                    int x = x0;
                    uint8_t status;
                    int16_t period;

                    for (;;) {
                        if (seen_stamp[x] == stamp) {
                            // 既出の値に戻った -> ここから先は同じ列の繰り返し
                            obuf.push_back((int16_t)x);
                            period = (int16_t)((obuf.size() - start - 1) - seen_pos[x]);
                            status = ST_LOOP;
                            break;
                        }
                        seen_stamp[x] = stamp;
                        seen_pos[x]   = (int)(obuf.size() - start);
                        obuf.push_back((int16_t)x);

                        const long long den = (3LL * x * x + a) % p;
                        if (den == 0) {
                            // f'(x) = 0 なので次の項が作れない
                            period = 0;
                            status = ST_ERROR;
                            break;
                        }
                        const long long x3  = (long long)x * x % p * x % p;
                        const long long num = ((2 * x3 - b) % p + p) % p;
                        const int nx = (int)(num * inv[den] % p);

                        if (nx == x) {
                            // 不動点 = f の根。軌道の末尾が解になっている
                            period = 1;
                            status = ST_CONVERGE;
                            break;
                        }
                        x = nx;
                    }

                    const size_t idx = (size_t)b * p + x0;
                    len_slab[idx] = (int16_t)(obuf.size() - start);
                    per_slab[idx] = period;
                    st_slab[idx]  = status;
                }
            }

            // 書き込みは a の昇順に 1 スレッドずつ。ここだけが直列。
#ifdef _OPENMP
#pragma omp ordered
#endif
            {
                // offset はこの時点で running が確定しているので埋められる
                for (size_t idx = 0; idx < (size_t)p * p; ++idx) {
                    off_slab[idx] = running;
                    running += len_slab[idx];
                }
                total_steps += (unsigned long long)obuf.size();

                append_1d(ds_orb, obuf, cursor);

                {   // offset の a 番目の断片 [a*p*p, (a+1)*p*p) を書く
                    hsize_t st[1] = {(hsize_t)a * p * p};
                    hsize_t ct[1] = {(hsize_t)p * p};
                    hid_t fs = H5Dget_space(ds_off);
                    check(H5Sselect_hyperslab(fs, H5S_SELECT_SET, st, NULL, ct, NULL),
                          "offset hyperslab");
                    hid_t ms = H5Screate_simple(1, ct, NULL);
                    check(H5Dwrite(ds_off, H5T_NATIVE_INT64, ms, fs, H5P_DEFAULT,
                                   off_slab.data()), "offset write");
                    H5Sclose(ms); H5Sclose(fs);
                }
                write_slab(ds_len, H5T_NATIVE_INT16, a, p, len_slab.data());
                write_slab(ds_per, H5T_NATIVE_INT16, a, p, per_slab.data());
                write_slab(ds_st,  H5T_NATIVE_UINT8, a, p, st_slab.data());
            }
        }
    }

    {   // 末尾要素 offset[p^3] = 総ステップ数（半開区間 [offset[i], offset[i+1]) 用）
        hsize_t st[1] = {(hsize_t)p * p * p};
        hsize_t ct[1] = {1};
        hid_t fs = H5Dget_space(ds_off);
        check(H5Sselect_hyperslab(fs, H5S_SELECT_SET, st, NULL, ct, NULL),
              "offset tail");
        hid_t ms = H5Screate_simple(1, ct, NULL);
        int64_t tail = running;
        check(H5Dwrite(ds_off, H5T_NATIVE_INT64, ms, fs, H5P_DEFAULT, &tail),
              "offset tail write");
        H5Sclose(ms); H5Sclose(fs);
    }

    write_i64_attr(file, "total_steps", (long long)total_steps);

    H5Dclose(ds_off);
    H5Dclose(ds_orb);
    H5Dclose(ds_per);
    H5Dclose(ds_st);
    H5Dclose(ds_len);
    H5Fclose(file);

    std::printf("  %-10s p=%-4d orbits=%-12llu steps=%-14llu\n",
                filename, p,
                (unsigned long long)p * p * p, total_steps);
    std::fflush(stdout);
}

int main() {
    if (P_MAX < 2) {
        std::fprintf(stderr, "P_MAX must be at least 2 (got %d)\n", P_MAX);
        return 1;
    }
    if (P_MAX > PRIMES[N_PRIMES - 1]) {
        std::fprintf(stderr,
                     "P_MAX=%d exceeds the prime table (max %d).\n",
                     P_MAX, PRIMES[N_PRIMES - 1]);
        return 1;
    }

    std::printf("generating up to p = %d\n", P_MAX);
    for (int i = 0; i < N_PRIMES; ++i) {
        if (PRIMES[i] > P_MAX) break;
        generate(PRIMES[i]);
    }
    std::printf("done.\n");
    return 0;
}
