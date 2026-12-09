# rvv-hexl

RISC-V (RVV 1.0) port of [Intel HEXL](https://github.com/intel/hexl) v1.2.6, built to plug
into OpenFHE through the same extension point Intel HEXL uses
([openfhe-hexl](https://github.com/openfheorg/openfhe-hexl)), and into Microsoft SEAL through
SEAL's own `SEAL_USE_INTEL_HEXL` option (no source changes on either side). It implements an RVV-aware HEXL backend,
measured on the SpaceMiT K3 (X100 and A100 clusters) against stock OpenFHE and the no-RVV
baseline. The protocol-level benchmarks that use it as a backend live in
[blindloop](https://github.com/raresifrim/blindloop); this repository only benchmarks the
library itself, like Intel HEXL does.

**Status: complete.** Every function of the Intel HEXL 1.2.6 API is implemented: scalar number
theory, the native kernels and the RVV kernels for all seven eltwise operations and the NTT
(forward and inverse, 64- and 32-bit lanes). The RVV NTT kernels are a first version whose
small-span stages (span below the vector length) still run underfilled; two strategies for them,
fused slides and a transposed layout, are selectable per kernel family at build time
(`make NTT_SMALL_SPAN_64=... NTT_SMALL_SPAN_32=... NTT_SMALL_SPAN_F64=...`, defaults and
measurements in `src/util/rvv-config.hpp`, layouts and contract in `src/ntt/ntt-rvv-small-span.hpp`).

```
OpenFHE (NATIVE_SIZE 64|32) ── openfhe-hexl HAL ──┐
                                                  ├─ intel::hexl API ── rvv-hexl
Microsoft SEAL 4.1 ── SEAL_USE_INTEL_HEXL ────────┘  (this repo)       ├─ dispatch (done)
                                                                       ├─ native C++ kernels (done)
                                                                       └─ RVV kernels (done)
```

## Quick start (K3 / RISC-V Ubuntu)

```bash
sudo apt install build-essential g++-14 cmake git python3 libssl-dev libgmp-dev libbenchmark-dev
```

```bash
make info                 # toolchain, -march, paths, selected OpenFHE configuration
make rvv-hexl-test        # correctness tests: RVV dispatch, then HEXL_DISABLE_RVV=1 (native)
```

Then:

```bash
make openfhe                          # stock OpenFHE, NATIVE_SIZE = CPU word size (64)
make openfhe NATIVE_SIZE=32           # stock, 32-bit words (best stock binfhe config)
make openfhe WITH_RVV_HEXL=ON         # OpenFHE + openfhe-hexl on top of rvv-hexl
make openfhe NATIVE_SIZE=32 WITH_RVV_HEXL=ON   # same with 32-bit words (binfhe)
make openfhe-check WITH_RVV_HEXL=ON   # OpenFHE's own unit tests on the port
make ISA=scalar openfhe-all           # the four above, built without V (no-RVV baseline)
make seal-all                         # Microsoft SEAL 4.1.2: stock + on top of rvv-hexl
make seal-check WITH_RVV_HEXL=ON      # BFV + CKKS round trips through every HEXL call SEAL makes
make bench && make ISA=scalar bench
bench/run.sh                          # full matrix, both K3 clusters -> results/<host>-<date>/
```

## Layout

```
include/hexl/        PUBLIC API, source-identical to Intel HEXL 1.2.6 (+ RVV tables, port-info)
src/number-theory/   scalar modular arithmetic (primes, roots, inverses)
src/eltwise/         7 elementwise ops: <op>.cpp = entry + dispatch + native,
                     <op>-rvv.cpp = RVV kernels
src/ntt/             NTT class (ntt.cpp), native radix-2, RVV kernels (ntt-rvv*: stages, small-span strategies)
src/util/            CPU detection, RVV helpers (rvv-util.hpp), lane types (rvv-config.hpp)
test/                self-contained tests with independent __int128 oracles
test/seal/           seal-smoke.cpp: end-to-end SEAL check (make seal-check)
bench/hexl/          HEXL-standard microbenchmarks (Google Benchmark)
bench/uarch/         vector-unit microbenchmarks: cycles/insn, bandwidth, thread scaling (K3 tuning)
bench/tools/         ailaunch: runs a command on the K3's A100 cluster
bench/run.sh         benchmark matrix runner (ISA x OpenFHE build x RVV on/off x cluster)
third_party/         OpenFHE / openfhe-hexl / SEAL / Google Benchmark build scripts
cmake/               HEXLConfig.cmake: lets OpenFHE and SEAL find this library as "HEXL 1.2.6"
docs/                FUTURE_WORK.md: ideas beyond the drop-in API
docs/rvv_intrinsics/ all RVA23 RVV intrinsics + searchable index, local only (make rvv-intrinsics-doc)
docs/tools/          scripts that fetch and index docs/rvv_intrinsics
```

## Make targets and knobs

Three components, each with its own targets. Every OpenFHE target acts on the configuration
selected by `NATIVE_SIZE` / `WITH_RVV_HEXL` (and `ISA`); every SEAL target on `WITH_RVV_HEXL`
(and `ISA`).

| rvv-hexl | What it does |
|---|---|
| `make rvv-hexl` (default goal) | `libhexl.a` + `libhexl.so` in `build/<ISA>-<BUILD>/lib` |
| `make rvv-hexl-test` (`test`) | build + run the tests; an RVV build runs them twice (RVV path, then native path) |
| `make rvv-hexl-bench` | `bench-hexl` (Google Benchmark; `make gbench` builds it locally if there's no system package) |
| `make uarch-bench` | `bench-uarch`: cycles per RVV instruction, load/store bandwidth and thread scaling on the current cluster (`ISA=rvv`; see [bench/uarch/README.md](bench/uarch/README.md)) |
| `make rvv-hexl-install` (`install`) | headers, libs, `lib/cmake/hexl-1.2.6/HEXLConfig.cmake`, `hexl.pc` into `PREFIX` |

| OpenFHE | What it does |
|---|---|
| `make openfhe` | configure + build + install OpenFHE v1.5.1 into `build/openfhe/<ISA>/n<NATIVE_SIZE>[-rvvhexl]/` |
| `make openfhe-check` | OpenFHE's `core_tests`, `pke_tests`, `binfhe_tests` for that build |
| `make openfhe-all` | the comparison set: `n64`, `n32`, `n64-rvvhexl`, `n32-rvvhexl` |
| `make openfhe-list` | what exists for this ISA (read from each install's `config_core.h`) |

| SEAL | What it does |
|---|---|
| `make seal` | configure + build + install SEAL v4.1.2 (static) into `build/seal/<ISA>/{stock,rvvhexl}/`; `WITH_RVV_HEXL=ON` builds it with `SEAL_USE_INTEL_HEXL=ON` on top of rvv-hexl |
| `make seal-check` | `test/seal/seal-smoke.cpp` (BFV + CKKS, checked exactly / within 1e-3) against that build; with `SEAL_TESTS=ON` also SEAL's `sealtest` |
| `make seal-all` | the comparison pair: `stock`, `rvvhexl` |
| `make seal-list` | what exists for this ISA (read from each install's `seal/util/config.h`) |

| Everything | |
|---|---|
| `make bench` | `rvv-hexl-bench` + `uarch-bench` (rvv) + `ailaunch` |
| `make run-bench` | `bench/run.sh` |
| `make rvv-intrinsics-doc` | all RVA23 RVV intrinsics + `INDEX.md` + grep-able `rva23-intrinsics.tsv` in `docs/rvv_intrinsics/` (git-ignored) |
| `make reconfigure` | forget the cached board/toolchain checks (after a compiler upgrade, or on another board) |
| `make info` / `clean` / `distclean` | |

| Variable | Values (default first) | Meaning |
|---|---|---|
| `ISA` | auto-detected `rvv`, or `scalar` (riscv64 only) | `scalar` = the rvv `-march` minus V: the base RISC-V point. Applies to rvv-hexl **and** OpenFHE. See [Board and toolchain detection](#board-and-toolchain-detection) |
| `BUILD` (or `CMAKE_BUILD_TYPE`) | `release`, `debug` | rvv-hexl only; `debug` enables every `HEXL_CHECK`, and `HEXL_VLOG=3` prints the dispatched kernel |
| `HEXL_SHARED_LIB` | `ON`, `OFF` | also build `libhexl.so` |
| `HEXL_TESTING` / `HEXL_BENCHMARK` | `OFF`, `ON` | `make rvv-hexl` also builds the test / bench binary |
| `NATIVE_SIZE` | CPU word size (64), `32` | OpenFHE's native integer width |
| `WITH_RVV_HEXL` | `OFF`, `ON` | build OpenFHE (or SEAL) with the HEXL backend on top of rvv-hexl (installs rvv-hexl of the same `ISA`/`BUILD` first; for OpenFHE, `NATIVE_SIZE` 64 or 32) |
| `OPENFHE_BENCHMARKS` / `OPENFHE_UNITTESTS` | `ON` / follows `WITH_RVV_HEXL` | build upstream OpenFHE's benchmark suite / unit tests |
| `SEAL_TESTS` | `OFF`, `ON` | also build SEAL's own `sealtest` (needs `libgtest-dev`) |
| `RISCV_MARCH` / `RISCV_SCALAR_MARCH` | auto-detected | force the `-march` for `ISA=rvv` / `ISA=scalar` (the toolchain checks still run) |
| `CROSS`, `RUN` | e.g. `riscv64-unknown-elf-`, `spike --isa=rv64gcv_zvl256b pk` | cross-build and run under a simulator |
| `SANITIZE` | `address`, `undefined` | sanitizer build |

`ON`/`OFF`, `1`/`0`, `yes`/`no` are all accepted.

Developing against OpenFHE: `libOPENFHEcore.so` loads `libhexl.so` from the rvv-hexl install,
so after changing a kernel `make rvv-hexl-install && make openfhe-check WITH_RVV_HEXL=ON` is
enough; no OpenFHE rebuild. If you change a **public header** (for example, add members to
`NTT`), rerun `make openfhe WITH_RVV_HEXL=ON`: OpenFHE compiles those headers into its own
code, and its incremental rebuild picks up the change.

Developing against SEAL: `libseal` is static and does not embed HEXL, so the smoke test and the
SEAL benches link `libhexl` themselves. After changing a kernel, `make rvv-hexl-install &&
make seal-check WITH_RVV_HEXL=ON` is enough; after a public-header change, rerun `make seal
WITH_RVV_HEXL=ON`. What SEAL calls, and with which arguments, is listed at the top of `test/seal/seal-smoke.cpp`.

Runtime switch: `HEXL_DISABLE_RVV=1` forces the native kernels in an RVV build (the counterpart
of upstream's `HEXL_DISABLE_AVX512DQ`).

## RVV intrinsics reference (the whole RVA23 vector ISA)

`make rvv-intrinsics-doc` assembles every RVV C intrinsic of the RVA23 profile in
`docs/rvv_intrinsics/` (git-ignored, ~160 MB) and indexes it
(`docs/tools/fetch-rvv-intrinsics.sh` + `gen-rvv-intrinsics-index.py`):

* [rvv-intrinsic-doc](https://github.com/riscv-non-isa/rvv-intrinsic-doc) `v1.0-ratified`: V, Zvfh, Zvfhmin;
* from its `main` branch (pinned commit): vector crypto (Zvbb ⊃ Zvkb, Zvbc, Zvkg, Zvkned,
  Zvknh[ab], Zvksed, Zvksh) and BF16 (Zvfbfmin, Zvfbfwma). Draft extensions are left out.

| File under `docs/rvv_intrinsics/` | Content |
|---|---|
| `INDEX.md` | per extension: RVA23 status, on the K3?, counts, chapter files, what the compiler lacks |
| `rva23-intrinsics.tsv` | one line per intrinsic: `name ext rva23 k3 gcc kind section proto file` |
| `doc/rvv-intrinsic-spec.adoc` | naming scheme, types, masks, tuples, `vsetvl`/`vget`/`vlenb` |
| `auto-generated/intrinsic_funcs/NN_*.adoc` | base V chapters (`00` loads/stores … `08` utilities) |
| `auto-generated/vector-crypto/intrinsic_funcs/` | Zvbb, Zvbc, Zvkg, Zvkned, Zvknh, Zvksed, Zvksh |
| `auto-generated/bfloat16/intrinsic_funcs/` | Zvfbfmin, Zvfbfwma (not on the K3) |
| `…/policy_funcs/…`, `…/overloaded_intrinsic_funcs/` | `_tu`/`_mu`/`_tum`/`_tumu` variants, short overloaded names |

```bash
grep -w __riscv_vbrev_v_u32m1 docs/rvv_intrinsics/rva23-intrinsics.tsv
```

The `gcc` column comes from compiling every name with your RISC-V compiler (native gcc on the
K3, `riscv64-*-gcc` elsewhere; override with `PROBE_CC=`). GCC 16.1 implements everything
except Zvbb's elementwise `vcpop.v`, the `_tu`/`_mu` policy variants of `vclz`/`vctz`, and a
few BF16 permutation/move intrinsics.

## Board and toolchain detection

On RISC-V, `ISA` and `-march` are not assumed: `mk/detect-riscv.sh` checks, once per toolchain,
that RVV can actually be used, and falls back to `ISA=scalar` (with a warning, even if you asked
for `ISA=rvv`) when it can't. `make info` shows the outcome.

1. **Board** (native builds): every hart in `/proc/cpuinfo` must report `v`. The `-march` only
   uses extensions that **all** harts report. This matters because GCC can use any `-march`
   extension anywhere in the library, so a `-march` wider than the CPU crashes with SIGILL even
   with RVV switched off at runtime.
   * RVA23 board (SpaceMiT K3): `-march=rva23u64`
   * RVV 1.0 but not RVA23 (e.g. SpacemiT K1): the board's own extensions, V included
   * no V, or only T-Head's pre-1.0 `xtheadvector` (e.g. JH7110, TH1520): scalar
2. **Toolchain**: the compiler must accept that `-march` and compile the RVV C intrinsics
   **v1.0** API the port uses (policy variants, tuple segment loads…): GCC >= 14 or LLVM >= 17.
   `__riscv_v_intrinsic` must be at least `12000` (v0.12, the API v1.0 froze): distribution GCC
   14/15 report `12000`, upstream GCC 16 reports `1000000`.

The scalar `-march` is always the rvv one minus V (on the K3: `rva23u64` without V/Zv*), so
`ISA=rvv` vs `ISA=scalar` isolates the vector unit and nothing else. Results are cached in
`build/config/`, and `make reconfigure` runs the checks again. Build directories rebuild
automatically when the compiler or flags change.

The library also checks V at runtime (`AT_HWCAP`, `HEXL_DISABLE_RVV`). Cross builds (`CROSS=`)
cannot see the target board, so pass `RISCV_MARCH=` for anything other than RVA23.

## Develop on a laptop with spike

The RVV code can be compiled and tested without the board.

**macOS.** With `riscv-gnu-toolchain`, `riscv-isa-sim` and `riscv-pk` installed (Homebrew tap
`riscv-software-src/riscv`, already on the development Mac):

```bash
make CROSS=riscv64-unknown-elf- RISCV_MARCH=rv64gcv \
     RUN="spike --isa=rv64gcv_zvl256b $(brew --prefix riscv-pk)/riscv64-unknown-elf/bin/pk" \
     TEST_ARGS=--quick test
```

**Ubuntu Linux** (x86-64 or arm64). Everything comes from apt: the Linux cross toolchain replaces
the bare-metal one, and QEMU user mode replaces spike + pk. The compiler must be GCC >= 14 (see
[Board and toolchain detection](#board-and-toolchain-detection)); on Ubuntu 24.04 that means the
versioned `-14` cross packages, hence the `CXX`/`CC` overrides:

```bash
sudo apt install g++-14-riscv64-linux-gnu binutils-riscv64-linux-gnu qemu-user
make CROSS=riscv64-linux-gnu- CXX=riscv64-linux-gnu-g++-14 CC=riscv64-linux-gnu-gcc-14 \
     RISCV_MARCH=rv64gcv \
     RUN="qemu-riscv64 -L /usr/riscv64-linux-gnu -cpu rv64,v=true,vlen=256" \
     TEST_ARGS=--quick test
```

On a release whose default cross compiler is already GCC >= 14, install `g++-riscv64-linux-gnu`
and drop the two overrides. `-L` gives QEMU the cross sysroot (dynamic loader, libstdc++).
The test banner must read `available=1 enabled=1`; `available=0` means V was not reported in
`AT_HWCAP` and only the native path ran. With `RUN=` set, `make test` runs the RVV path only;
prefix the command with `HEXL_DISABLE_RVV=1` for the native one.

Spike also works on Ubuntu, but nothing it needs is packaged at a usable version: `riscv-isa-sim`
and `riscv-pk` are not in apt, and `gcc-riscv64-unknown-elf` is older than GCC 14 on 24.04 (the
toolchain check would fall back to `ISA=scalar`). Build `riscv-gnu-toolchain` (newlib,
`--with-arch=rv64gcv --with-abi=lp64d`), `riscv-isa-sim` and `riscv-pk` from source, then run the
macOS command with `RUN="spike --isa=rv64gcv_zvl256b <prefix>/riscv64-unknown-elf/bin/pk"`.

`zvl256b` (spike) or `vlen=256` (QEMU) emulates the X100 VLEN, `zvl1024b` / `vlen=1024` the
A100's. Simulators check correctness only; their timings mean nothing. The build is RISC-V only:
without `CROSS=`, `make` stops on a non-RISC-V host.

## Relation to the upstream Intel HEXL / OpenFHE builds

Upstream Intel HEXL is a standalone CMake project:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DHEXL_SHARED_LIB=ON -DCMAKE_INSTALL_PREFIX=/opt/hexl
cmake --build build -j                 # + unit-test and bench_hexl (HEXL_TESTING/HEXL_BENCHMARK default ON)
cmake --build build --target unittest
cmake --build build --target bench
cmake --install build
```

| Upstream Intel HEXL (CMake) | rvv-hexl (make) |
|---|---|
| `cmake --build build` | `make rvv-hexl` |
| `--target unittest` (GoogleTest `unit-test`) | `make rvv-hexl-test` (self-contained `hexl-tests`) |
| `--target bench` (`bench_hexl`) | `make rvv-hexl-bench` (`bench-hexl`) |
| `cmake --install build` | `make rvv-hexl-install` |
| `-DCMAKE_BUILD_TYPE=Debug` (turns on `HEXL_DEBUG`) | `BUILD=debug` (or `CMAKE_BUILD_TYPE=Debug`) |
| `-DHEXL_SHARED_LIB=ON` (default OFF) | `HEXL_SHARED_LIB=ON` (default ON: OpenFHE is built shared) |
| `-DHEXL_TESTING` / `-DHEXL_BENCHMARK` (default ON) | same names, default OFF |
| `-DHEXL_EXPERIMENTAL`, `HEXL_DOCS`, `HEXL_COVERAGE` | not ported |
| CPU feature detection with google/cpu_features at runtime | `HEXL_HAS_RVV` at compile time + `AT_HWCAP` at runtime |
| `HEXL_DISABLE_AVX512DQ=1` | `HEXL_DISABLE_RVV=1` |
| installs `lib/cmake/hexl-1.2.6/HEXLConfig.cmake` (`HEXL::hexl`) | installs the same package and target name |

On the OpenFHE side, upstream uses
[openfhe-configurator](https://github.com/openfheorg/openfhe-configurator): an interactive
script that stages the `openfhe-hexl` overlay onto an `openfhe-development` checkout and builds
it with `-DWITH_INTEL_HEXL=ON`. OpenFHE then either downloads and builds Intel HEXL itself
(CMake ExternalProject, v1.2.6) or uses a prebuilt one
(`-DINTEL_HEXL_PREBUILT=ON -DINTEL_HEXL_HINT_DIR=/opt/hexl`).
`make openfhe WITH_RVV_HEXL=ON` does the same staging non-interactively and always takes the
prebuilt route, with `INTEL_HEXL_HINT_DIR` pointing at the rvv-hexl install.
`WITH_RVV_HEXL=OFF` builds the plain `openfhe-development` checkout, which contains no HEXL code.

## Notes

* The repository path must not contain spaces (GNU make limitation).
* Upstream's HEXL backend only works at `NATIVE_SIZE=64`: it casts coefficient vectors to
  `uint64_t*`. rvv-hexl adds a `uint32_t` API (`HEXL_RVV_HAS_32BIT_API`), and
  `third_party/patches/openfhe-hexl-wordsize.py` makes the overlay use OpenFHE's own word type,
  so `WITH_RVV_HEXL=ON` also works at `NATIVE_SIZE=32`.
* The overlay routes only OpenFHE's NTTs, multiplications and modulus switches to HEXL.
  `third_party/patches/openfhe-hexl-add.py` and `openfhe-hexl-sub.py` also route its additions
  and subtractions, and `openfhe-binfhe-keyswitch.py` turns binfhe's LWE key switching into
  vector subtractions (results: `results/hexl-sub-2026-10-14/REPORT.md`, local).
* `EltwiseMultAddMod` (`HEXL_RVV_HAS_MULT_ADD_MOD`, both storage words) is an rvv-hexl extension:
  `(a * b + c) mod q` on three vectors in one pass, for binfhe's accumulation
  (`acc += digit * key`): 1.05-1.33x faster than `EltwiseMultMod` + `EltwiseAddMod` (RVV),
  1.09-1.22x scalar. `openfhe-hexl-multadd.py` and `openfhe-binfhe-multadd.py` make binfhe's
  external products call it (binfhe 1.03-1.17x on the X100); staging OpenFHE with
  `OPENFHE_HEXL_MULADD=0` keeps the two calls, as a baseline.
* BFV routing: `seal-hexl-keyswitch.py` and `seal-hexl-baseconv.py` move SEAL's key switching
  (`EltwiseMultAddMod`) and RNS base conversion (`EltwiseReduceMod` / `EltwiseFMAMod`) onto
  rvv-hexl, only in HEXL builds (`SEAL_RVV_HEXL_KEYSWITCH=0` / `SEAL_RVV_HEXL_BASECONV=0` keep
  SEAL's code); `openfhe-pke-keyswitch-multadd.py` makes OpenFHE's hybrid key switching
  accumulate with `ModMulAddEq`.
* `SignedDigitDecompose` (`HEXL_RVV_HAS_SIGNED_DIGIT_DECOMPOSE`, both storage words) is an
  rvv-hexl extension: binfhe's signed gadget decomposition on whole vectors, one output
  polynomial per digit (the lowest digit dropped, as OpenFHE does). `openfhe-binfhe-decompose.py`
  makes `RingGSWAccumulator::SignedDigitDecompose` call it; `OPENFHE_HEXL_DECOMPOSE=0` keeps
  OpenFHE's loop. RVV kernels: the next value in one rounding shift (`vssra`, RNU), the digit's
  modular form with `vminu`, every digit of a strip in registers; e32 lanes for q < 2^31, e64
  otherwise. Against OpenFHE's loop at STD128 (`BM_SignedDigitDecompose` vs
  `BM_SignedDigitDecomposeOpenFHELoop`, N = 1024, g = 7, 3 digits): 3.4x (X100) and 16.6x (A100) on
  uint64_t storage, 11.9x and 35x on uint32_t.
* `BaseConvert` (`HEXL_RVV_HAS_BASE_CONVERT`, 64-bit storage) is an rvv-hexl extension: OpenFHE's
  approximate RNS base conversion (`ApproxSwitchCRTBasis`, run by HYBRID key switching in ModUp
  and ModDown) on whole vectors of coefficients, bit for bit OpenFHE's result. Scalar in
  OpenFHE (128-bit sums and Barrett reductions): 15% (X100) and 33% (A100) of the CKKS central
  node's FHE time after rvv-hexl (blindloop `ckks_openfhe` profiles). The native kernel uses
  Shoup products with lazy sums; the RVV kernel (`src/eltwise/eltwise-base-convert-rvv.cpp`)
  runs the same arithmetic on strips of coefficients. `openfhe-pke-baseconv.py` routes OpenFHE
  to it by default (`OPENFHE_HEXL_BASECONV=0` keeps OpenFHE's loop). Tests:
  `Eltwise_BaseConvert`, `RvvLanes_BaseConvert`; benchmarks: `BM_BaseConvert` against
  `BM_BaseConvertOpenFHELoop` (OpenFHE's loop), `BM_Lanes_BaseConvert`.
  `BaseConvertExact` (`HEXL_RVV_HAS_BASE_CONVERT_EXACT`, scaffold) is the exact conversion of
  OpenFHE's `SwitchCRTBasis` (the HPS base extensions of BFV multiplication): the same sum minus
  alpha Q, alpha = floor(0.5 + sum y_i / q_i) in double, OpenFHE's `qInv` and `alphaQModp` as
  inputs. Scalar in OpenFHE: with `ScaleAndRound`, 16% of `bfv_openfhe`'s central node on the
  X100 and 26% on the A100. Native and RVV kernels are stubs on OpenFHE's arithmetic. Tests:
  `Eltwise_BaseConvertExact` (OpenFHE's procedure, and X mod p exactly for L <= 2),
  `RvvLanes_BaseConvertExact`; benchmarks: `BM_BaseConvertExact` against
  `BM_SwitchCRTBasisOpenFHELoop`, `BM_Lanes_BaseConvertExact`.
* `EltwiseExternalProductMod` (`HEXL_RVV_HAS_EXTERNAL_PRODUCT`, both storage words) is an
  rvv-hexl extension (scaffold): the external product of OpenFHE binfhe's blind rotation
  (`AddToAccCGGI` / `AddToAccDM` / `AddToAccLMKCDEY`: the k digit polynomials times the
  bootstrapping key, summed per accumulator polynomial, times the monomials) in one call.
  OpenFHE runs it as one `EltwiseMultMod` plus k `EltwiseMultAddMod` per sum, each a full pass
  with a full reduction; the fused kernel reads every digit and key polynomial once and keeps
  the sums in registers. Native and RVV kernels are stubs on the defining sums for now. Tests:
  `Eltwise_ExternalProduct` (against OpenFHE's call sequence), `RvvLanes_ExternalProduct`;
  benchmarks: `BM_ExternalProduct` against `BM_ExternalProductOpenFHESequence`,
  `BM_Lanes_ExternalProduct`.
* `EltwiseDotProductMod` (`HEXL_RVV_HAS_DOT_PRODUCT`, both storage words) is an rvv-hexl
  extension (scaffold): result[m] (+)= post * sum_i a[i] * b[i M + m], the inner loop of key
  switching (SEAL `switch_key_inplace`, OpenFHE `KeySwitchBV`, both run today as one
  `EltwiseMultAddMod` per digit and key component) and, with the monomial as `post`, of one
  key of binfhe's CGGI step. Lazy inputs (`input_mod_factor` 1, 2, 4) as SEAL's digits come
  from the lazy NTT. RVV32 (q < 2^30), FP64 (2^30 <= q < 2^50 with the FP64 path on) and RVV64
  kernels, all stubs on the defining sums for now. Tests: `Eltwise_DotProduct` (against SEAL's
  and OpenFHE's call sequences, and two calls against `EltwiseExternalProductMod`),
  `RvvLanes_DotProduct`; benchmarks: `BM_DotProduct` against `BM_DotProductSequence`
  (TFHE, bfv_openfhe, bfv_seal and ckks_seal shapes), `BM_Lanes_DotProduct`,
  `BM_Lanes_DotProductF64`.
* FP64 paths (on by default): for 2^30 <= q < 2^50 the modular multiply can run on the FP64
  FMA (the double-precision method of van der Hoeven, Lecerf and Quintin), which the K3 retires at 4 elements per cycle against 1
  for the e64 integer multiply (`results/ntt-width-2026-10-20`). `src/util/fp64-mod.hpp` has the
  method and the shared condition (`ModMulFp64Applicable`); the NTT (`src/ntt/ntt-rvv-fp64.hpp`:
  `NttFp64Applicable`, `UseNttFp64`, double twiddle tables) and `EltwiseMultMod` / `FMAMod` /
  `MultAddMod` (`src/eltwise/eltwise-fp64-rvv.cpp`, `UseEltwiseFp64`) have kernel templates at
  `vfloat64m1_t`..`m8_t`; the NTT has the same compile-time small-span strategies as the integer
  NTT (`rvv::cfg::NttSmallSpanF64`). The public functions dispatch to them while
  `rvv::cfg::kNttFp64` / `kEltwiseFp64` are on (the default; `false` keeps the integer paths). Tests: `RvvLanes_NttFp64*`,
  `RvvLanes_EltwiseFp64`; benchmarks: `--benchmark_filter=F64` (the `void` rows are the integer
  baselines). Below 2^30 (binfhe's 27-bit Q) the e32 integer lanes stay faster; no FP32 path: q
  < 2^22 only, and no faster than the e32 integer lanes (`fma-throughput32.txt`).
* License: proprietary, all rights reserved, except the files derived from Intel HEXL, which
  remain Apache-2.0 (see Copyright and license).

## Copyright and license

Copyright (C) 2026 Rares Ifrim, National University of Science and Technology POLITEHNICA Bucharest.
All rights reserved. rvv-hexl is proprietary: see [LICENSE](LICENSE).

The exception are the files derived from [Intel HEXL](https://github.com/intel/hexl) 1.2.6,
Copyright (C) 2020 Intel Corporation: they keep Intel's copyright notice, carry a "Modifications
Copyright" line for the changes and remain under the
[Apache License 2.0](LICENSES/Apache-2.0.txt) (their header says `SPDX-License-Identifier:
Apache-2.0`). Files written for the port carry the notice above and "All rights reserved". See
[NOTICE](NOTICE).
