# kwemu `-Dkwemu-stats` X-Ray Profile

- **Timestamp**: 2026-12-26T06:08:21.822Z
- **Args mode**: bench_args | **Extra Wasmtime flags**: `(none)`

## JIT Execution, Hand-backs, Region Hops & TLB Walks

| Benchmark | Backend | Minsns | MIPS | Compiles | Entries | Handbacks | HB/M | RegionHops | Chained | SlowLk | Decoded | Walks r/w/x | Generic % |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| e2e_sqlite | `cranelift` | 297.5 | 434.8 | 164 (1.34 MiB) | 1,099,174 | 2,503 | 8 | 13,391,679 | 13,556,426 | 8,450 | 8,252 | 1444/5961/396 | 0.04% |
| e2e_sqlite | `winch` | 297.5 | 296.6 | 225 (1.32 MiB) | 585,100 | 2,575 | 9 | 14,725,943 | 14,769,113 | 8,451 | 8,253 | 1372/5882/396 | 0.04% |
| e2e_quickjs | `cranelift` | 396.5 | 494.9 | 180 (1.51 MiB) | 1,179,001 | 5 | 0 | 16,361,130 | 13,723,767 | 6,012 | 5,858 | 335/731/308 | 0.04% |
| e2e_quickjs | `winch` | 396.5 | 332.4 | 259 (1.66 MiB) | 671,142 | 93 | 0 | 16,804,828 | 16,159,953 | 6,012 | 5,858 | 323/731/308 | 0.04% |
| e2e_zstd | `cranelift` | 319.7 | 1061.5 | 69 (613.7 KiB) | 151,653 | 11,461 | 36 | 6,013,038 | 3,039,191 | 4,736 | 2,803 | 955/2137/202 | 0.02% |
| e2e_zstd | `winch` | 319.7 | 828.7 | 117 (762.4 KiB) | 104,360 | 11,641 | 36 | 6,722,704 | 3,204,385 | 4,736 | 2,803 | 927/2146/202 | 0.02% |
| e2e_chess | `cranelift` | 517.6 | 1509.0 | 36 (325.2 KiB) | 162,012 | 250 | 0 | 18,031,966 | 14,526,173 | 1,407 | 1,399 | 269/599/16 | 0.00% |
| e2e_chess | `winch` | 517.6 | 576.0 | 41 (256.8 KiB) | 84,610 | 256 | 0 | 17,278,773 | 15,826,339 | 1,407 | 1,399 | 258/600/16 | 0.00% |
| e2e_transformer | `cranelift` | 261.9 | 1261.0 | 73 (407.2 KiB) | 48,923 | 960 | 4 | 1,468,545 | 2,789,207 | 872 | 863 | 488/1989/18 | 0.41% |
| e2e_transformer | `winch` | 261.9 | 526.0 | 79 (339.7 KiB) | 40,383 | 864 | 3 | 1,727,560 | 2,540,643 | 872 | 863 | 499/2185/18 | 0.43% |
| huffman | `cranelift` | 119.3 | 1534.6 | 26 (115.8 KiB) | 49,007 | 8 | 0 | 7,915,257 | 1,788,702 | 452 | 446 | 32/51/12 | 0.00% |
| huffman | `winch` | 119.3 | 855.7 | 32 (136.1 KiB) | 18,300 | 10 | 0 | 7,884,761 | 1,919,770 | 452 | 446 | 30/52/12 | 0.00% |
| json_parse | `cranelift` | 100.4 | 479.7 | 50 (502.4 KiB) | 466,166 | 16 | 0 | 2,054,664 | 3,514,946 | 1,227 | 1,148 | 39/47/38 | 0.13% |
| json_parse | `winch` | 100.4 | 339.0 | 67 (411.7 KiB) | 244,511 | 23 | 0 | 2,304,423 | 4,144,361 | 1,227 | 1,148 | 39/47/38 | 0.09% |
| bytecode_vm | `cranelift` | 102.3 | 854.7 | 17 (98.2 KiB) | 120,466 | 0 | 0 | 3,924,802 | 4,943,092 | 404 | 398 | 14/11/12 | 0.01% |
| bytecode_vm | `winch` | 102.3 | 429.6 | 24 (107.8 KiB) | 47,665 | 0 | 0 | 5,263,203 | 3,900,504 | 404 | 398 | 14/11/12 | 0.01% |
| q8_matmul | `cranelift` | 55.6 | 1292.5 | 10 (66.7 KiB) | 1,537 | 26 | 0 | 1,183,794 | 203 | 348 | 342 | 53/130/12 | 0.43% |
| q8_matmul | `winch` | 55.6 | 733.1 | 12 (53.0 KiB) | 1,644 | 27 | 0 | 1,183,794 | 267 | 348 | 342 | 52/131/12 | 0.39% |

## Top Executed A64 Decoded Ops (from interpreter / block-tier counters)

| Benchmark | Backend | Top 8 Executed Ops (name:share%) |
| --- | --- | --- |
| e2e_sqlite | `cranelift` | `mov`:8.6%, `ldr64_i`:8.4%, `add_i`:7.3%, `bcond_x`:6.2%, `movi`:5.3%, `ldr32_i`:4.5%, `cbz_x`:4.5%, `adds_i`:3.5% |
| e2e_sqlite | `winch` | `mov`:8.4%, `ldr64_i`:8.1%, `add_i`:7.5%, `bcond_x`:6.0%, `movi`:5.2%, `cbz_x`:4.3%, `ldr32_i`:4.1%, `adds_i`:3.4% |
| e2e_quickjs | `cranelift` | `mov`:13.9%, `add_i`:9.0%, `bcond_x`:8.6%, `adds_i`:7.1%, `ldr64_i`:6.4%, `ldp64`:5.4%, `ldr32_i`:4.0%, `stp64`:3.9% |
| e2e_quickjs | `winch` | `mov`:13.8%, `add_i`:8.7%, `bcond_x`:8.5%, `adds_i`:6.9%, `ldr64_i`:6.0%, `ldp64`:4.9%, `ldr32_i`:4.0%, `stp64`:3.8% |
| e2e_zstd | `cranelift` | `add_i`:8.2%, `add_rr`:7.4%, `bcond_x`:7.0%, `adds_rr`:6.4%, `mov`:5.6%, `adds_i`:5.5%, `bcond`:3.7%, `ubfm`:3.1% |
| e2e_zstd | `winch` | `add_i`:8.7%, `add_rr`:7.0%, `bcond_x`:6.8%, `adds_rr`:6.1%, `mov`:5.5%, `adds_i`:5.4%, `bcond`:3.5%, `ubfm`:2.7% |
| e2e_chess | `cranelift` | `add_i`:8.3%, `bcond_x`:8.1%, `adds_i`:7.6%, `logic_r`:6.4%, `movi`:5.0%, `mov`:4.6%, `ldp64`:3.9%, `bcond`:3.4% |
| e2e_chess | `winch` | `add_i`:7.7%, `bcond_x`:6.7%, `adds_i`:6.6%, `logic_r`:5.7%, `op_161`:5.7%, `mov`:5.2%, `movi`:5.0%, `cbz_x`:3.9% |
| e2e_transformer | `cranelift` | `generic`:25.5%, `op_191`:8.9%, `add_i`:7.5%, `adds_i`:5.9%, `bcond`:5.0%, `op_171`:4.3%, `ldr_v`:4.1%, `op_189`:2.7% |
| e2e_transformer | `winch` | `generic`:27.7%, `op_191`:10.3%, `add_i`:6.2%, `adds_i`:5.4%, `op_171`:4.2%, `ldr_v`:4.1%, `bcond`:3.8%, `op_189`:2.4% |
| huffman | `cranelift` | `bcond_x`:9.7%, `adds_i`:9.7%, `add_i`:9.0%, `mov`:7.8%, `adds_rr`:6.4%, `bcond`:5.1%, `ldr32_r`:4.9%, `str32_r`:4.2% |
| huffman | `winch` | `add_i`:11.3%, `bcond_x`:8.9%, `adds_i`:8.8%, `str32_r`:6.8%, `ldr32_r`:6.3%, `mov`:5.8%, `adds_rr`:5.6%, `ldr8_r`:3.8% |
| json_parse | `cranelift` | `add_i`:8.3%, `mov`:6.6%, `bcond_x`:6.3%, `adds_i`:6.1%, `adds_rr`:5.2%, `ldp64`:4.6%, `movi`:4.3%, `csel`:3.9% |
| json_parse | `winch` | `add_i`:8.3%, `mov`:6.2%, `adds_i`:5.9%, `bcond_x`:5.8%, `ldp64`:4.3%, `adds_rr`:4.2%, `movi`:3.9%, `bl`:3.7% |
| bytecode_vm | `cranelift` | `ldr8_i`:19.8%, `add_i`:14.5%, `ldr64_r`:13.2%, `addsub_r`:7.5%, `str64_r`:5.7%, `br`:5.5%, `ldr32_i`:3.4%, `adds_i`:3.3% |
| bytecode_vm | `winch` | `ldr8_i`:20.3%, `ldr64_r`:13.8%, `add_i`:13.3%, `addsub_r`:6.4%, `str64_r`:5.7%, `br`:4.7%, `b`:3.3%, `ldr32_i`:3.3% |
| q8_matmul | `cranelift` | `generic`:23.5%, `op_191`:13.5%, `adds_i`:7.4%, `add_i`:6.5%, `bcond`:5.5%, `logic_r`:4.7%, `ldr_q_r`:4.7%, `ldr_v`:4.0% |
| q8_matmul | `winch` | `generic`:25.9%, `op_191`:15.3%, `adds_i`:6.3%, `add_i`:5.2%, `ldr_v`:4.5%, `logic_r`:4.0%, `bcond`:3.9%, `ldr_q_i`:3.5% |

