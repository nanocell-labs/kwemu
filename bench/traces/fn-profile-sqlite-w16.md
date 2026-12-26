# Per-Function Host ARM64 Expansion Profile — `e2e_sqlite.elf` (elf-aot)

- **Timestamp**: 2026-12-26T14:00:45.152Z
- **Mode**: `elf-aot` (attribution: `manifest+wasm`, Cranelift `--opt-level speed`, Wasm opt: `O3`)
- **Disassembler**: `objdump`
- **Artifacts**: `.cwasm` = **7944.1 KiB**, `.wasm` = **3148.2 KiB**
- **Matched Functions**: **1594 / 1594** guest functions (1552 unique bodies, 42 deduplicated stubs; `3203` Cranelift functions in `.cwasm`)
- **Aggregate Weighted Expansion Ratio (matched bodies)**: **5.63×** (`232,718` native AArch64 → `1,311,041` host Cranelift ARM64 insns; median **4.17×**, p90 **10.58×**)
- **Whole-Module Expansion Ratio (incl. wrappers/helpers)**: **5.91×** (`234,916` guest `.text` → `1,387,946` total `.cwasm` insns)
- **Aggregate Stack Spill %**: **42.10%** matched bodies / **41.31%** whole `.cwasm` (pure `ldr/str/ldur/stur`: **40.71%**)
- **Goldilocks Split Candidates** (`host_insns > 2500` OR `stack_spill_pct > 15%`): **1286 / 1552** functions (**96.1%** of matched host ARM64 insns; `105` oversized `>2500`, `1286` high-spill `>15%`)

## 1. Top-20 Biggest Functions (by Host Cranelift ARM64 Insns)

| Rank | Function | Guest VA | Native Insns | Host ARM64 Insns | Expansion | Stack Spill % | Branches | Mem Ops | Goldilocks | Wasm Fn# |
| ---: | --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| 1 | `sub_1066f94` | `0x1066f94` | 9,991 | **85,853** | **8.59×** | 58.3% | 5,890 | 61,341 | **SPLIT (size+spill)** | 321 |
| 2 | `sub_10a0dd4` | `0x10a0dd4` | 5,083 | **43,707** | **8.60×** | 56.5% | 2,868 | 31,433 | **SPLIT (size+spill)** | 572 |
| 3 | `sub_1094394` | `0x1094394` | 4,966 | **36,381** | **7.33×** | 55.5% | 2,593 | 25,569 | **SPLIT (size+spill)** | 530 |
| 4 | `sub_107cf38` | `0x107cf38` | 2,719 | **21,798** | **8.02×** | 50.1% | 1,300 | 15,906 | **SPLIT (size+spill)** | 419 |
| 5 | `sub_1038e94` | `0x1038e94` | 3,239 | **18,874** | **5.83×** | 44.0% | 1,656 | 10,689 | **SPLIT (size+spill)** | 19 |
| 6 | `sub_10b9184` | `0x10b9184` | 2,594 | **16,973** | **6.54×** | 53.6% | 1,740 | 11,168 | **SPLIT (size+spill)** | 709 |
| 7 | `sub_10efd04` | `0x10efd04` | 2,661 | **16,200** | **6.09×** | 42.9% | 1,293 | 9,579 | **SPLIT (size+spill)** | 936 |
| 8 | `sub_10d2f30` | `0x10d2f30` | 2,723 | **15,488** | **5.69×** | 47.7% | 1,312 | 9,398 | **SPLIT (size+spill)** | 830 |
| 9 | `sub_109b9b8` | `0x109b9b8` | 2,035 | **14,675** | **7.21×** | 54.3% | 1,048 | 10,321 | **SPLIT (size+spill)** | 551 |
| 10 | `sub_108b3bc` | `0x108b3bc` | 2,518 | **13,109** | **5.21×** | 42.5% | 1,192 | 7,317 | **SPLIT (size+spill)** | 508 |
| 11 | `sub_109db8c` | `0x109db8c` | 1,702 | **12,582** | **7.39×** | 50.7% | 902 | 8,941 | **SPLIT (size+spill)** | 553 |
| 12 | `sub_10d5e4c` | `0x10d5e4c` | 2,206 | **12,020** | **5.45×** | 46.5% | 1,307 | 6,686 | **SPLIT (size+spill)** | 833 |
| 13 | `sub_107211c` | `0x107211c` | 1,071 | **11,289** | **10.54×** | 50.4% | 719 | 8,530 | **SPLIT (size+spill)** | 343 |
| 14 | `sub_10bda6c` | `0x10bda6c` | 2,054 | **10,282** | **5.01×** | 45.8% | 1,170 | 5,778 | **SPLIT (size+spill)** | 726 |
| 15 | `sub_1104bb4` | `0x1104bb4` | 1,620 | **8,675** | **5.35×** | 35.5% | 911 | 4,350 | **SPLIT (size+spill)** | 1079 |
| 16 | `sub_1051f44` | `0x1051f44` | 1,177 | **8,262** | **7.02×** | 38.7% | 685 | 4,241 | **SPLIT (size+spill)** | 1626 |
| 17 | `leaf_1114844` | `0x1114844` | 1,765 | **7,994** | **4.53×** | 36.2% | 838 | 3,703 | **SPLIT (size+spill)** | 1212 |
| 18 | `sub_10c5c88` | `0x10c5c88` | 1,463 | **7,812** | **5.34×** | 46.3% | 761 | 4,605 | **SPLIT (size+spill)** | 771 |
| 19 | `sub_10d1794` | `0x10d1794` | 959 | **7,621** | **7.95×** | 52.0% | 635 | 4,772 | **SPLIT (size+spill)** | 827 |
| 20 | `sub_10af944` | `0x10af944` | 972 | **7,253** | **7.46×** | 44.5% | 603 | 3,929 | **SPLIT (size+spill)** | 631 |

## 2. Top-20 Highest Expansion Ratio Functions (`native_insns >= 16`)

| Rank | Function | Guest VA | Native Insns | Host ARM64 Insns | Expansion | Stack Spill % | Branches | Mem Ops | Goldilocks | Wasm Fn# |
| ---: | --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| 1 | `sub_1063b78` | `0x1063b78` | 31 | 509 | **16.42×** | 36.1% | 27 | 361 | **SPLIT (spill)** | 294 |
| 2 | `sub_105aa78` | `0x105aa78` | 88 | 1,424 | **16.18×** | 46.1% | 83 | 1,081 | **SPLIT (spill)** | 224 |
| 3 | `sub_10583a0` | `0x10583a0` | 22 | 355 | **16.14×** | 37.2% | 21 | 249 | **SPLIT (spill)** | 202 |
| 4 | `sub_10639bc` | `0x10639bc` | 111 | 1,769 | **15.94×** | 40.7% | 87 | 1,390 | **SPLIT (spill)** | 293 |
| 5 | `sub_1063e50` | `0x1063e50` | 184 | 2,813 | **15.29×** | 38.9% | 141 | 2,099 | **SPLIT (size+spill)** | 296 |
| 6 | `sub_1088264` | `0x1088264` | 68 | 1,033 | **15.19×** | 32.6% | 54 | 745 | **SPLIT (spill)** | 488 |
| 7 | `leaf_1113250` | `0x1113250` | 18 | 270 | **15.00×** | 40.0% | 15 | 188 | **SPLIT (spill)** | 2755 |
| 8 | `sub_1076cdc` | `0x1076cdc` | 212 | 3,149 | **14.85×** | 35.4% | 166 | 2,302 | **SPLIT (size+spill)** | 357 |
| 9 | `sub_1042b90` | `0x1042b90` | 49 | 724 | **14.78×** | 30.4% | 39 | 502 | **SPLIT (spill)** | 66 |
| 10 | `leaf_11135f8` | `0x11135f8` | 17 | 251 | **14.76×** | 47.4% | 13 | 189 | **SPLIT (spill)** | 1185 |
| 11 | `sub_104aa04` | `0x104aa04` | 59 | 854 | **14.47×** | 40.5% | 44 | 641 | **SPLIT (spill)** | 1527 |
| 12 | `leaf_1114670` | `0x1114670` | 26 | 368 | **14.15×** | 36.1% | 26 | 246 | **SPLIT (spill)** | 1209 |
| 13 | `sub_1063bf4` | `0x1063bf4` | 151 | 2,088 | **13.83×** | 39.5% | 103 | 1,568 | **SPLIT (spill)** | 295 |
| 14 | `sub_1038bec` | `0x1038bec` | 27 | 368 | **13.63×** | 36.1% | 20 | 250 | **SPLIT (spill)** | 17 |
| 15 | `sub_1078dd8` | `0x1078dd8` | 27 | 368 | **13.63×** | 36.1% | 20 | 250 | **SPLIT (spill)** | 368 |
| 16 | `sub_107be7c` | `0x107be7c` | 20 | 272 | **13.60×** | 33.5% | 24 | 164 | **SPLIT (spill)** | 399 |
| 17 | `sub_1081f2c` | `0x1081f2c` | 117 | 1,576 | **13.47×** | 33.4% | 102 | 1,150 | **SPLIT (spill)** | 437 |
| 18 | `sub_1041b34` | `0x1041b34` | 28 | 377 | **13.46×** | 35.3% | 27 | 251 | **SPLIT (spill)** | 60 |
| 19 | `sub_1057844` | `0x1057844` | 326 | 4,379 | **13.43×** | 39.9% | 380 | 2,855 | **SPLIT (size+spill)** | 196 |
| 20 | `sub_1055ac4` | `0x1055ac4` | 87 | 1,168 | **13.43×** | 37.0% | 72 | 827 | **SPLIT (spill)** | 175 |

## 3. Top-10 Highest Register-Spill Pressure Functions (`host_insns >= 64`)

| Rank | Function | Guest VA | Native Insns | Host ARM64 Insns | Expansion | Stack Spill % | Pure Spill % | Spills | Goldilocks |
| ---: | --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| 1 | `sub_10e91b4` | `0x10e91b4` | 155 | 1,331 | 8.59× | **69.0%** | 68.1% | 918 | **SPLIT (spill)** |
| 2 | `sub_10eaff0` | `0x10eaff0` | 269 | 2,750 | 10.22× | **63.7%** | 63.2% | 1,751 | **SPLIT (size+spill)** |
| 3 | `sub_10e8940` | `0x10e8940` | 176 | 1,256 | 7.14× | **63.1%** | 62.2% | 793 | **SPLIT (spill)** |
| 4 | `sub_10da058` | `0x10da058` | 639 | 5,390 | 8.44× | **61.9%** | 61.7% | 3,338 | **SPLIT (size+spill)** |
| 5 | `sub_10c8c44` | `0x10c8c44` | 1,051 | 5,968 | 5.68× | **60.6%** | 60.4% | 3,616 | **SPLIT (size+spill)** |
| 6 | `sub_109a894` | `0x109a894` | 878 | 6,790 | 7.73× | **59.3%** | 59.2% | 4,029 | **SPLIT (size+spill)** |
| 7 | `sub_10901b0` | `0x10901b0` | 657 | 4,405 | 6.70× | **58.8%** | 58.0% | 2,590 | **SPLIT (size+spill)** |
| 8 | `sub_105dbfc` | `0x105dbfc` | 269 | 2,291 | 8.52× | **58.6%** | 58.0% | 1,342 | **SPLIT (spill)** |
| 9 | `sub_108f2a4` | `0x108f2a4` | 963 | 6,502 | 6.75× | **58.4%** | 57.8% | 3,794 | **SPLIT (size+spill)** |
| 10 | `sub_1066f94` | `0x1066f94` | 9,991 | 85,853 | 8.59× | **58.3%** | 58.3% | 50,065 | **SPLIT (size+spill)** |
