# kwemu `-Dkwemu-stats` X-Ray Profile

- **Timestamp**: 2026-12-26T00:29:50.786Z
- **Args mode**: bench_args | **Extra Wasmtime flags**: `(none)`

## JIT Execution, Hand-backs, Region Hops & TLB Walks

| Benchmark | Backend | Minsns | MIPS | Compiles | Entries | Handbacks | HB/M | RegionHops | Chained | SlowLk | Decoded | Walks r/w/x | Generic % |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| e2e_sqlite | `cranelift` | 297.5 | 397.9 | 175 (1.53 MiB) | 1,116,840 | 20,930 | 70 | 13,381,669 | 13,547,709 | 8,450 | 8,252 | 1849/5354/396 | 0.04% |
| e2e_sqlite | `winch` | 297.5 | 266.3 | 237 (1.50 MiB) | 615,336 | 32,294 | 109 | 14,648,417 | 14,817,343 | 8,451 | 8,253 | 1849/5355/396 | 0.04% |
| e2e_quickjs | `cranelift` | 396.5 | 451.5 | 183 (1.61 MiB) | 1,187,994 | 6,162 | 16 | 16,398,982 | 13,675,204 | 5,921 | 5,767 | 342/823/308 | 0.04% |
| e2e_quickjs | `winch` | 396.5 | 302.7 | 260 (1.76 MiB) | 684,222 | 8,432 | 21 | 17,136,490 | 15,814,306 | 5,921 | 5,767 | 342/826/308 | 0.04% |
| e2e_zstd | `cranelift` | 319.7 | 919.4 | 70 (654.6 KiB) | 165,238 | 20,858 | 65 | 5,799,736 | 3,243,139 | 4,736 | 2,803 | 1196/3308/202 | 0.03% |
| e2e_zstd | `winch` | 319.7 | 693.7 | 120 (800.0 KiB) | 121,453 | 21,347 | 67 | 6,523,705 | 3,379,091 | 4,736 | 2,803 | 1196/3319/202 | 0.03% |
| e2e_chess | `cranelift` | 517.6 | 1423.7 | 39 (398.4 KiB) | 171,001 | 9,484 | 18 | 17,902,695 | 14,642,213 | 1,407 | 1,399 | 275/1044/16 | 0.00% |
| e2e_chess | `winch` | 517.6 | 535.9 | 44 (317.6 KiB) | 93,882 | 9,628 | 19 | 16,931,110 | 16,036,964 | 1,407 | 1,399 | 275/1052/16 | 0.00% |
| e2e_transformer | `cranelift` | 261.9 | 1118.5 | 75 (424.4 KiB) | 49,375 | 1,435 | 5 | 1,468,545 | 2,789,001 | 872 | 863 | 824/2949/18 | 0.42% |
| e2e_transformer | `winch` | 261.9 | 482.6 | 81 (365.9 KiB) | 45,891 | 929 | 4 | 1,674,721 | 2,582,789 | 872 | 863 | 824/2961/18 | 0.45% |
| huffman | `cranelift` | 119.3 | 1434.6 | 26 (120.4 KiB) | 49,061 | 107 | 1 | 7,845,609 | 1,858,311 | 452 | 446 | 32/63/12 | 0.00% |
| huffman | `winch` | 119.3 | 779.8 | 32 (142.8 KiB) | 18,384 | 129 | 1 | 7,884,736 | 1,919,738 | 452 | 446 | 32/64/12 | 0.00% |
| json_parse | `cranelift` | 100.4 | 456.5 | 50 (518.0 KiB) | 466,503 | 410 | 4 | 2,054,483 | 3,514,788 | 1,226 | 1,147 | 39/57/38 | 0.13% |
| json_parse | `winch` | 100.4 | 309.8 | 67 (427.4 KiB) | 244,931 | 464 | 5 | 2,304,158 | 4,144,219 | 1,226 | 1,147 | 39/57/38 | 0.09% |
| bytecode_vm | `cranelift` | 102.3 | 743.4 | 17 (103.1 KiB) | 120,466 | 0 | 0 | 3,892,026 | 4,975,868 | 404 | 398 | 14/13/12 | 0.01% |
| bytecode_vm | `winch` | 102.3 | 357.7 | 21 (97.4 KiB) | 47,658 | 0 | 0 | 5,197,139 | 3,966,575 | 404 | 398 | 14/13/12 | 0.01% |
| q8_matmul | `cranelift` | 55.6 | 729.1 | 10 (71.5 KiB) | 1,549 | 26 | 0 | 1,183,794 | 203 | 349 | 343 | 56/158/12 | 0.43% |
| q8_matmul | `winch` | 55.6 | 590.1 | 12 (66.8 KiB) | 1,660 | 27 | 0 | 1,183,794 | 267 | 349 | 343 | 56/159/12 | 0.39% |

## Top Executed A64 Decoded Ops (from interpreter / block-tier counters)

| Benchmark | Backend | Top 8 Executed Ops (name:share%) |
| --- | --- | --- |
| e2e_sqlite | `cranelift` | `mov`:8.6%, `ldr64_i`:8.5%, `add_i`:7.3%, `bcond_x`:6.1%, `movi`:5.3%, `ldr32_i`:4.5%, `cbz_x`:4.5%, `adds_i`:3.5% |
| e2e_sqlite | `winch` | `ldr64_i`:8.3%, `mov`:8.3%, `add_i`:7.4%, `bcond_x`:6.0%, `movi`:5.0%, `cbz_x`:4.3%, `ldr32_i`:4.1%, `adds_i`:3.3% |
| e2e_quickjs | `cranelift` | `mov`:13.9%, `add_i`:9.0%, `bcond_x`:8.6%, `adds_i`:7.1%, `ldr64_i`:6.4%, `ldp64`:5.4%, `ldr32_i`:4.0%, `stp64`:3.9% |
| e2e_quickjs | `winch` | `mov`:13.7%, `add_i`:8.7%, `bcond_x`:8.5%, `adds_i`:6.9%, `ldr64_i`:6.0%, `ldp64`:4.9%, `ldr32_i`:3.9%, `stp64`:3.8% |
| e2e_zstd | `cranelift` | `add_i`:8.2%, `add_rr`:7.4%, `bcond_x`:7.0%, `adds_rr`:6.3%, `adds_i`:5.5%, `mov`:5.4%, `bcond`:3.7%, `ubfm`:3.1% |
| e2e_zstd | `winch` | `add_i`:8.6%, `add_rr`:7.1%, `bcond_x`:6.8%, `adds_rr`:6.1%, `mov`:5.4%, `adds_i`:5.4%, `bcond`:3.5%, `ldr64_i`:2.9% |
| e2e_chess | `cranelift` | `add_i`:8.2%, `bcond_x`:8.1%, `adds_i`:7.6%, `logic_r`:6.2%, `movi`:5.0%, `mov`:4.6%, `ldp64`:4.4%, `bcond`:3.2% |
| e2e_chess | `winch` | `add_i`:7.7%, `bcond_x`:6.9%, `adds_i`:6.7%, `logic_r`:5.3%, `op_161`:5.2%, `movi`:5.1%, `mov`:5.0%, `ldp64`:4.8% |
| e2e_transformer | `cranelift` | `generic`:25.9%, `op_191`:9.4%, `add_i`:7.4%, `adds_i`:5.8%, `bcond`:4.9%, `op_171`:4.2%, `ldr_v`:4.1%, `op_189`:2.6% |
| e2e_transformer | `winch` | `generic`:27.8%, `op_191`:10.4%, `add_i`:6.4%, `adds_i`:5.3%, `ldr_v`:4.1%, `op_171`:4.1%, `bcond`:3.7%, `op_167`:2.6% |
| huffman | `cranelift` | `bcond_x`:9.7%, `adds_i`:9.7%, `add_i`:9.0%, `mov`:7.8%, `adds_rr`:6.4%, `bcond`:5.1%, `ldr32_r`:4.9%, `str32_r`:4.2% |
| huffman | `winch` | `add_i`:11.2%, `bcond_x`:8.9%, `adds_i`:8.8%, `str32_r`:6.8%, `ldr32_r`:6.3%, `mov`:5.8%, `adds_rr`:5.6%, `ldr8_r`:3.8% |
| json_parse | `cranelift` | `add_i`:8.3%, `mov`:6.6%, `bcond_x`:6.3%, `adds_i`:6.1%, `adds_rr`:5.2%, `ldp64`:4.6%, `movi`:4.3%, `csel`:3.9% |
| json_parse | `winch` | `add_i`:8.3%, `mov`:6.2%, `adds_i`:5.9%, `bcond_x`:5.8%, `ldp64`:4.3%, `adds_rr`:4.2%, `movi`:3.9%, `bl`:3.7% |
| bytecode_vm | `cranelift` | `ldr8_i`:19.8%, `add_i`:14.5%, `ldr64_r`:13.2%, `addsub_r`:7.5%, `str64_r`:5.7%, `br`:5.5%, `ldr32_i`:3.4%, `adds_i`:3.3% |
| bytecode_vm | `winch` | `ldr8_i`:20.3%, `ldr64_r`:13.8%, `add_i`:13.3%, `addsub_r`:6.4%, `str64_r`:5.7%, `br`:4.7%, `b`:3.3%, `ldr32_i`:3.3% |
| q8_matmul | `cranelift` | `generic`:23.5%, `op_191`:13.5%, `adds_i`:7.4%, `add_i`:6.5%, `bcond`:5.5%, `logic_r`:4.7%, `ldr_q_r`:4.7%, `ldr_v`:4.0% |
| q8_matmul | `winch` | `generic`:25.9%, `op_191`:15.3%, `adds_i`:6.3%, `add_i`:5.2%, `ldr_v`:4.5%, `logic_r`:4.0%, `bcond`:3.9%, `ldr_q_i`:3.5% |

