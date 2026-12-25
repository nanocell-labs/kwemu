# kwemu `-Dkwemu-stats` X-Ray Profile

- **Timestamp**: 2026-12-25T20:26:21.088Z
- **Args mode**: bench_args | **Extra Wasmtime flags**: `(none)`

## JIT Execution, Hand-backs, Region Hops & TLB Walks

| Benchmark | Backend | Minsns | MIPS | Compiles | Entries | Handbacks | HB/M | RegionHops | Chained | SlowLk | Decoded | Walks r/w/x | Generic % |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| e2e_sqlite | `cranelift` | 297.5 | 370.8 | 175 (1.58 MiB) | 1,126,637 | 20,910 | 70 | 13,241,094 | 13,611,224 | 8,449 | 8,251 | 1849/5354/396 | 0.13% |
| e2e_sqlite | `winch` | 297.5 | 258.6 | 259 (1.50 MiB) | 464,528 | 31,292 | 105 | 13,717,413 | 16,080,909 | 8,449 | 8,251 | 1849/5355/396 | 0.04% |
| e2e_quickjs | `cranelift` | 396.5 | 424.0 | 180 (1.64 MiB) | 1,161,508 | 6,167 | 16 | 15,969,724 | 13,951,100 | 5,921 | 5,767 | 342/823/308 | 0.11% |
| e2e_quickjs | `winch` | 396.5 | 288.0 | 291 (1.88 MiB) | 513,435 | 8,508 | 21 | 16,420,695 | 16,888,191 | 5,921 | 5,767 | 342/826/308 | 0.04% |
| e2e_zstd | `cranelift` | 319.7 | 924.9 | 65 (612.7 KiB) | 157,049 | 20,792 | 65 | 6,297,876 | 3,094,097 | 4,736 | 2,803 | 1256/3308/202 | 0.04% |
| e2e_zstd | `winch` | 319.7 | 660.9 | 125 (858.6 KiB) | 95,432 | 21,447 | 67 | 6,426,377 | 3,398,475 | 4,736 | 2,803 | 1256/3319/202 | 0.03% |
| e2e_chess | `cranelift` | 517.6 | 1248.5 | 35 (374.6 KiB) | 157,370 | 9,205 | 18 | 14,387,921 | 18,049,042 | 1,407 | 1,399 | 275/1044/16 | 0.02% |
| e2e_chess | `winch` | 517.6 | 486.2 | 46 (343.3 KiB) | 66,152 | 9,958 | 19 | 16,170,626 | 16,803,279 | 1,407 | 1,399 | 275/1052/16 | 0.00% |
| e2e_transformer | `cranelift` | 261.9 | 790.4 | 65 (367.1 KiB) | 90,168 | 890 | 3 | 1,722,072 | 2,369,316 | 872 | 863 | 824/2931/18 | 1.45% |
| e2e_transformer | `winch` | 261.9 | 455.3 | 79 (362.1 KiB) | 33,440 | 927 | 4 | 1,672,239 | 2,610,132 | 872 | 863 | 824/2961/18 | 0.45% |
| huffman | `cranelift` | 119.3 | 1239.4 | 26 (127.6 KiB) | 49,061 | 107 | 1 | 7,773,138 | 1,928,192 | 452 | 446 | 32/63/12 | 0.00% |
| huffman | `winch` | 119.3 | 721.0 | 32 (153.7 KiB) | 15,378 | 129 | 1 | 7,747,158 | 2,060,798 | 452 | 446 | 32/64/12 | 0.00% |
| json_parse | `cranelift` | 100.4 | 435.7 | 50 (532.5 KiB) | 453,831 | 395 | 4 | 1,987,901 | 3,575,787 | 1,226 | 1,147 | 39/57/38 | 0.19% |
| json_parse | `winch` | 100.4 | 299.0 | 74 (465.3 KiB) | 168,225 | 459 | 5 | 1,922,010 | 4,661,777 | 1,226 | 1,147 | 39/57/38 | 0.07% |
| bytecode_vm | `cranelift` | 102.3 | 671.7 | 16 (102.3 KiB) | 116,195 | 0 | 0 | 3,350,213 | 5,527,690 | 404 | 398 | 14/13/12 | 0.02% |
| bytecode_vm | `winch` | 102.3 | 342.9 | 17 (90.1 KiB) | 29,205 | 0 | 0 | 4,761,474 | 4,442,605 | 404 | 398 | 14/13/12 | 0.00% |
| q8_matmul | `cranelift` | 55.6 | 518.3 | 6 (66.3 KiB) | 604 | 7 | 0 | 1,175,055 | 202 | 349 | 343 | 56/141/12 | 1.12% |
| q8_matmul | `winch` | 55.6 | 572.8 | 12 (68.5 KiB) | 1,661 | 27 | 0 | 1,183,794 | 267 | 349 | 343 | 56/159/12 | 0.39% |

## Top Executed A64 Decoded Ops (from interpreter / block-tier counters)

| Benchmark | Backend | Top 8 Executed Ops (name:share%) |
| --- | --- | --- |
| e2e_sqlite | `cranelift` | `mov`:8.5%, `ldr64_i`:8.4%, `add_i`:7.2%, `bcond_x`:6.1%, `movi`:5.2%, `ldr32_i`:4.4%, `cbz_x`:4.4%, `adds_i`:3.4% |
| e2e_sqlite | `winch` | `ldr64_i`:8.5%, `mov`:8.2%, `add_i`:7.2%, `bcond_x`:6.1%, `movi`:4.8%, `cbz_x`:4.4%, `ldr32_i`:4.2%, `adds_rr`:3.5% |
| e2e_quickjs | `cranelift` | `mov`:13.9%, `add_i`:8.9%, `bcond_x`:8.6%, `adds_i`:7.1%, `ldr64_i`:6.1%, `ldp64`:5.3%, `stp64`:4.1%, `ldr32_i`:3.8% |
| e2e_quickjs | `winch` | `mov`:13.6%, `add_i`:8.7%, `bcond_x`:8.4%, `adds_i`:7.0%, `ldr64_i`:5.8%, `ldp64`:5.4%, `stp64`:3.9%, `ldr32_i`:3.8% |
| e2e_zstd | `cranelift` | `add_i`:8.4%, `add_rr`:7.3%, `bcond_x`:6.7%, `adds_rr`:6.2%, `mov`:5.2%, `adds_i`:5.2%, `bcond`:3.6%, `ubfm`:3.1% |
| e2e_zstd | `winch` | `add_i`:8.7%, `add_rr`:7.2%, `bcond_x`:6.8%, `adds_rr`:6.1%, `mov`:5.4%, `adds_i`:5.3%, `bcond`:3.5%, `ubfm`:2.7% |
| e2e_chess | `cranelift` | `add_i`:8.5%, `bcond_x`:8.1%, `adds_i`:7.2%, `logic_r`:6.5%, `movi`:4.7%, `ldp64`:4.6%, `mov`:3.5%, `ldr32_r`:3.1% |
| e2e_chess | `winch` | `add_i`:7.6%, `bcond_x`:6.3%, `adds_i`:6.2%, `logic_r`:5.7%, `ldp64`:5.5%, `op_161`:5.5%, `movi`:5.0%, `mov`:4.9% |
| e2e_transformer | `cranelift` | `generic`:29.0%, `op_191`:11.3%, `add_i`:6.7%, `adds_i`:5.7%, `ldr_v`:4.1%, `bcond`:4.0%, `op_189`:2.7%, `op_167`:2.6% |
| e2e_transformer | `winch` | `generic`:28.1%, `op_191`:10.5%, `add_i`:6.3%, `adds_i`:5.4%, `op_171`:4.1%, `ldr_v`:3.9%, `bcond`:3.7%, `op_167`:2.6% |
| huffman | `cranelift` | `bcond_x`:9.7%, `adds_i`:9.7%, `add_i`:9.0%, `mov`:7.8%, `adds_rr`:6.4%, `bcond`:5.1%, `ldr32_r`:4.9%, `str32_r`:4.2% |
| huffman | `winch` | `add_i`:11.1%, `bcond_x`:9.1%, `adds_i`:8.7%, `str32_r`:6.8%, `ldr32_r`:6.4%, `adds_rr`:5.7%, `mov`:5.5%, `ldr8_r`:3.8% |
| json_parse | `cranelift` | `add_i`:8.4%, `mov`:7.1%, `bcond_x`:6.5%, `adds_i`:6.3%, `adds_rr`:4.7%, `movi`:4.3%, `ldp64`:4.1%, `csel`:3.7% |
| json_parse | `winch` | `add_i`:8.5%, `bcond_x`:6.5%, `mov`:6.3%, `adds_i`:6.0%, `adds_rr`:4.6%, `ldp64`:4.2%, `movi`:4.2%, `csel`:3.3% |
| bytecode_vm | `cranelift` | `ldr8_i`:20.2%, `add_i`:13.8%, `ldr64_r`:13.3%, `addsub_r`:7.3%, `str64_r`:5.7%, `br`:5.3%, `adds_i`:3.3%, `ldr32_i`:3.0% |
| bytecode_vm | `winch` | `ldr8_i`:19.8%, `add_i`:13.7%, `ldr64_r`:13.2%, `addsub_r`:7.1%, `str64_r`:5.5%, `br`:5.3%, `adds_i`:3.3%, `ldr32_i`:2.9% |
| q8_matmul | `cranelift` | `generic`:28.0%, `op_191`:16.7%, `adds_i`:6.4%, `add_i`:5.0%, `ldr_v`:4.4%, `logic_r`:4.3%, `bcond`:4.2%, `ldr_q_i`:3.3% |
| q8_matmul | `winch` | `generic`:25.9%, `op_191`:15.3%, `adds_i`:6.3%, `add_i`:5.2%, `ldr_v`:4.5%, `logic_r`:4.0%, `bcond`:3.9%, `ldr_q_i`:3.5% |

