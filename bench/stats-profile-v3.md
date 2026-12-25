# kwemu `-Dkwemu-stats` X-Ray Profile

- **Timestamp**: 2026-12-25T21:06:38.950Z
- **Args mode**: bench_args | **Extra Wasmtime flags**: `(none)`

## JIT Execution, Hand-backs, Region Hops & TLB Walks

| Benchmark | Backend | Minsns | MIPS | Compiles | Entries | Handbacks | HB/M | RegionHops | Chained | SlowLk | Decoded | Walks r/w/x | Generic % |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| e2e_sqlite | `cranelift` | 297.5 | 368.6 | 175 (1.57 MiB) | 1,126,637 | 20,910 | 70 | 13,241,094 | 13,611,224 | 8,449 | 8,251 | 1849/5354/396 | 0.13% |
| e2e_sqlite | `winch` | 297.5 | 245.9 | 237 (1.60 MiB) | 615,360 | 32,301 | 109 | 14,585,095 | 14,880,641 | 8,451 | 8,253 | 1849/5355/396 | 0.04% |
| e2e_quickjs | `cranelift` | 396.5 | 422.5 | 180 (1.63 MiB) | 1,161,508 | 6,167 | 16 | 15,969,724 | 13,951,100 | 5,921 | 5,767 | 342/823/308 | 0.11% |
| e2e_quickjs | `winch` | 396.5 | 292.4 | 260 (1.90 MiB) | 682,800 | 8,432 | 21 | 17,083,323 | 15,870,784 | 5,921 | 5,767 | 342/826/308 | 0.04% |
| e2e_zstd | `cranelift` | 319.7 | 902.4 | 65 (616.6 KiB) | 166,151 | 20,850 | 65 | 6,221,491 | 3,148,635 | 4,736 | 2,803 | 1256/3308/202 | 0.04% |
| e2e_zstd | `winch` | 319.7 | 684.1 | 120 (856.3 KiB) | 121,520 | 21,413 | 67 | 6,523,695 | 3,379,034 | 4,736 | 2,803 | 1256/3319/202 | 0.03% |
| e2e_chess | `cranelift` | 517.6 | 1301.8 | 35 (359.8 KiB) | 157,370 | 9,205 | 18 | 14,387,921 | 18,049,042 | 1,407 | 1,399 | 275/1044/16 | 0.02% |
| e2e_chess | `winch` | 517.6 | 506.6 | 43 (337.1 KiB) | 93,874 | 9,628 | 19 | 16,540,497 | 16,194,100 | 1,407 | 1,399 | 275/1052/16 | 0.00% |
| e2e_transformer | `cranelift` | 261.9 | 801.8 | 65 (365.0 KiB) | 90,168 | 890 | 3 | 1,722,072 | 2,369,316 | 872 | 863 | 824/2931/18 | 1.45% |
| e2e_transformer | `winch` | 261.9 | 458.9 | 79 (356.3 KiB) | 38,979 | 929 | 4 | 1,674,702 | 2,596,593 | 872 | 863 | 824/2961/18 | 0.45% |
| huffman | `cranelift` | 119.3 | 1282.2 | 26 (127.1 KiB) | 49,061 | 107 | 1 | 7,773,138 | 1,928,192 | 452 | 446 | 32/63/12 | 0.00% |
| huffman | `winch` | 119.3 | 724.4 | 32 (153.1 KiB) | 18,384 | 129 | 1 | 7,746,984 | 2,054,888 | 452 | 446 | 32/64/12 | 0.00% |
| json_parse | `cranelift` | 100.4 | 425.6 | 50 (531.1 KiB) | 453,831 | 395 | 4 | 1,987,901 | 3,575,787 | 1,226 | 1,147 | 39/57/38 | 0.19% |
| json_parse | `winch` | 100.4 | 318.1 | 67 (456.7 KiB) | 244,931 | 464 | 5 | 2,304,158 | 4,144,219 | 1,226 | 1,147 | 39/57/38 | 0.09% |
| bytecode_vm | `cranelift` | 102.3 | 684.1 | 16 (102.2 KiB) | 116,195 | 0 | 0 | 3,350,213 | 5,527,690 | 404 | 398 | 14/13/12 | 0.02% |
| bytecode_vm | `winch` | 102.3 | 348.0 | 21 (104.0 KiB) | 47,657 | 0 | 0 | 5,148,635 | 4,015,080 | 404 | 398 | 14/13/12 | 0.01% |
| q8_matmul | `cranelift` | 55.6 | 485.8 | 6 (66.0 KiB) | 604 | 7 | 0 | 1,175,055 | 202 | 349 | 343 | 56/141/12 | 1.12% |
| q8_matmul | `winch` | 55.6 | 568.5 | 12 (68.0 KiB) | 1,660 | 27 | 0 | 1,183,794 | 267 | 349 | 343 | 56/159/12 | 0.39% |

## Top Executed A64 Decoded Ops (from interpreter / block-tier counters)

| Benchmark | Backend | Top 8 Executed Ops (name:share%) |
| --- | --- | --- |
| e2e_sqlite | `cranelift` | `mov`:8.5%, `ldr64_i`:8.4%, `add_i`:7.2%, `bcond_x`:6.1%, `movi`:5.2%, `ldr32_i`:4.4%, `cbz_x`:4.4%, `adds_i`:3.4% |
| e2e_sqlite | `winch` | `ldr64_i`:8.3%, `mov`:8.3%, `add_i`:7.4%, `bcond_x`:6.0%, `movi`:5.0%, `cbz_x`:4.3%, `ldr32_i`:4.1%, `adds_i`:3.3% |
| e2e_quickjs | `cranelift` | `mov`:13.9%, `add_i`:8.9%, `bcond_x`:8.6%, `adds_i`:7.1%, `ldr64_i`:6.1%, `ldp64`:5.3%, `stp64`:4.1%, `ldr32_i`:3.8% |
| e2e_quickjs | `winch` | `mov`:13.8%, `add_i`:8.7%, `bcond_x`:8.5%, `adds_i`:6.8%, `ldr64_i`:6.0%, `ldp64`:4.9%, `ldr32_i`:3.9%, `stp64`:3.8% |
| e2e_zstd | `cranelift` | `add_i`:8.4%, `add_rr`:7.3%, `bcond_x`:6.8%, `adds_rr`:6.1%, `adds_i`:5.4%, `mov`:5.3%, `bcond`:3.6%, `ubfm`:3.1% |
| e2e_zstd | `winch` | `add_i`:8.6%, `add_rr`:7.1%, `bcond_x`:6.8%, `adds_rr`:6.1%, `mov`:5.4%, `adds_i`:5.4%, `bcond`:3.5%, `ldr64_i`:2.9% |
| e2e_chess | `cranelift` | `add_i`:8.5%, `bcond_x`:8.1%, `adds_i`:7.2%, `logic_r`:6.5%, `movi`:4.7%, `ldp64`:4.6%, `mov`:3.5%, `ldr32_r`:3.1% |
| e2e_chess | `winch` | `add_i`:7.7%, `bcond_x`:6.9%, `adds_i`:6.7%, `logic_r`:5.3%, `op_161`:5.2%, `movi`:5.1%, `mov`:5.0%, `ldp64`:4.8% |
| e2e_transformer | `cranelift` | `generic`:29.0%, `op_191`:11.3%, `add_i`:6.7%, `adds_i`:5.7%, `ldr_v`:4.1%, `bcond`:4.0%, `op_189`:2.7%, `op_167`:2.6% |
| e2e_transformer | `winch` | `generic`:28.0%, `op_191`:10.6%, `add_i`:6.4%, `adds_i`:5.3%, `ldr_v`:4.1%, `op_171`:4.0%, `bcond`:3.7%, `op_167`:2.6% |
| huffman | `cranelift` | `bcond_x`:9.7%, `adds_i`:9.7%, `add_i`:9.0%, `mov`:7.8%, `adds_rr`:6.4%, `bcond`:5.1%, `ldr32_r`:4.9%, `str32_r`:4.2% |
| huffman | `winch` | `add_i`:11.2%, `bcond_x`:8.9%, `adds_i`:8.8%, `str32_r`:6.8%, `ldr32_r`:6.3%, `mov`:5.8%, `adds_rr`:5.6%, `ldr8_r`:3.8% |
| json_parse | `cranelift` | `add_i`:8.4%, `mov`:7.1%, `bcond_x`:6.5%, `adds_i`:6.3%, `adds_rr`:4.7%, `movi`:4.3%, `ldp64`:4.1%, `csel`:3.7% |
| json_parse | `winch` | `add_i`:8.3%, `mov`:6.2%, `adds_i`:5.9%, `bcond_x`:5.8%, `ldp64`:4.3%, `adds_rr`:4.2%, `movi`:3.9%, `bl`:3.7% |
| bytecode_vm | `cranelift` | `ldr8_i`:20.2%, `add_i`:13.8%, `ldr64_r`:13.3%, `addsub_r`:7.3%, `str64_r`:5.7%, `br`:5.3%, `adds_i`:3.3%, `ldr32_i`:3.0% |
| bytecode_vm | `winch` | `ldr8_i`:20.3%, `ldr64_r`:13.8%, `add_i`:13.3%, `addsub_r`:6.4%, `str64_r`:5.7%, `br`:4.7%, `b`:3.3%, `ldr32_i`:3.3% |
| q8_matmul | `cranelift` | `generic`:28.0%, `op_191`:16.7%, `adds_i`:6.4%, `add_i`:5.0%, `ldr_v`:4.4%, `logic_r`:4.3%, `bcond`:4.2%, `ldr_q_i`:3.3% |
| q8_matmul | `winch` | `generic`:25.9%, `op_191`:15.3%, `adds_i`:6.3%, `add_i`:5.2%, `ldr_v`:4.5%, `logic_r`:4.0%, `bcond`:3.9%, `ldr_q_i`:3.5% |

