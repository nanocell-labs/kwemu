# kwemu `-Dkwemu-stats` X-Ray Profile

- **Timestamp**: 2026-12-25T18:41:31.336Z
- **Args mode**: bench_args | **Extra Wasmtime flags**: `--chain`

## JIT Execution, Hand-backs, Region Hops & TLB Walks

| Benchmark | Backend | Minsns | MIPS | Compiles | Entries | Handbacks | HB/M | RegionHops | Chained | SlowLk | Decoded | Walks r/w/x | Generic % |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| e2e_sqlite | `cranelift` | 297.5 | 219.6 | 182 (1.23 MiB) | 1,573,381 | 29,145 | 98 | 13,447,294 | 12,306,075 | 8,451 | 8,253 | 3403/5355/396 | 0.13% |
| e2e_quickjs | `cranelift` | 396.5 | 280.7 | 180 (1.20 MiB) | 1,472,611 | 7,089 | 18 | 16,168,518 | 13,034,996 | 5,921 | 5,767 | 342/823/308 | 0.10% |
| e2e_zstd | `cranelift` | 319.7 | 579.8 | 63 (490.5 KiB) | 344,731 | 183,623 | 574 | 6,612,357 | 2,722,834 | 4,736 | 2,803 | 298449/3854/202 | 0.05% |
| e2e_chess | `cranelift` | 517.6 | 748.5 | 37 (276.5 KiB) | 276,476 | 9,366 | 18 | 15,311,073 | 17,145,153 | 1,407 | 1,399 | 275/1044/16 | 0.02% |
| e2e_transformer | `cranelift` | 261.9 | 473.7 | 64 (329.8 KiB) | 152,296 | 890 | 3 | 1,521,757 | 2,406,407 | 872 | 863 | 830/2934/18 | 1.52% |
| huffman | `cranelift` | 119.3 | 782.1 | 26 (96.0 KiB) | 59,638 | 107 | 1 | 8,054,293 | 1,628,353 | 452 | 446 | 32/63/12 | 0.00% |
| json_parse | `cranelift` | 100.4 | 229.9 | 43 (344.6 KiB) | 905,323 | 358 | 4 | 2,139,934 | 2,317,324 | 1,226 | 1,147 | 39/57/38 | 0.29% |
| bytecode_vm | `cranelift` | 102.3 | 439.3 | 20 (94.0 KiB) | 190,759 | 0 | 0 | 4,542,129 | 4,164,960 | 404 | 398 | 14/13/12 | 0.02% |
| q8_matmul | `cranelift` | 55.6 | 322.1 | 6 (67.5 KiB) | 604 | 7 | 0 | 1,175,055 | 202 | 349 | 343 | 59/144/12 | 1.11% |

## Top Executed A64 Decoded Ops (from interpreter / block-tier counters)

| Benchmark | Backend | Top 8 Executed Ops (name:share%) |
| --- | --- | --- |
| e2e_sqlite | `cranelift` | `mov`:8.7%, `ldr64_i`:8.2%, `add_i`:7.3%, `bcond_x`:6.0%, `movi`:5.4%, `ldr32_i`:4.3%, `cbz_x`:4.3%, `adds_i`:3.5% |
| e2e_quickjs | `cranelift` | `mov`:14.0%, `add_i`:8.8%, `bcond_x`:8.5%, `adds_i`:7.0%, `ldr64_i`:6.3%, `ldp64`:5.3%, `stp64`:3.9%, `ldr32_i`:3.8% |
| e2e_zstd | `cranelift` | `add_i`:8.0%, `add_rr`:7.8%, `bcond_x`:6.8%, `adds_rr`:6.7%, `mov`:5.0%, `adds_i`:4.9%, `bcond`:3.8%, `ldr32_r`:3.8% |
| e2e_chess | `cranelift` | `add_i`:8.6%, `bcond_x`:7.6%, `adds_i`:7.3%, `logic_r`:6.0%, `mov`:4.4%, `movi`:4.3%, `cbz_x`:3.5%, `ldp64`:3.2% |
| e2e_transformer | `cranelift` | `generic`:29.0%, `op_191`:11.3%, `add_i`:6.3%, `adds_i`:5.5%, `ldr_v`:4.0%, `bcond`:3.8%, `op_189`:2.5%, `op_167`:2.5% |
| huffman | `cranelift` | `adds_i`:9.8%, `bcond_x`:9.4%, `add_i`:9.4%, `mov`:8.2%, `adds_rr`:6.2%, `bcond`:5.3%, `ldr32_r`:4.8%, `str32_r`:4.1% |
| json_parse | `cranelift` | `add_i`:8.7%, `mov`:7.0%, `bcond_x`:5.9%, `adds_i`:5.4%, `ldp64`:5.0%, `adds_rr`:4.4%, `movi`:4.3%, `bl`:3.7% |
| bytecode_vm | `cranelift` | `ldr8_i`:20.7%, `ldr64_r`:14.1%, `add_i`:13.4%, `addsub_r`:6.6%, `str64_r`:5.8%, `br`:4.7%, `b`:3.5%, `ldr32_i`:3.4% |
| q8_matmul | `cranelift` | `generic`:28.1%, `op_191`:16.8%, `adds_i`:6.4%, `add_i`:5.0%, `ldr_v`:4.4%, `logic_r`:4.3%, `bcond`:4.2%, `ldr_q_i`:3.3% |

