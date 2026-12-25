# kwemu `-Dkwemu-stats` X-Ray Profile

- **Timestamp**: 2026-12-25T19:40:51.215Z
- **Args mode**: bench_args | **Extra Wasmtime flags**: `(none)`

## JIT Execution, Hand-backs, Region Hops & TLB Walks

| Benchmark | Backend | Minsns | MIPS | Compiles | Entries | Handbacks | HB/M | RegionHops | Chained | SlowLk | Decoded | Walks r/w/x | Generic % |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| e2e_sqlite | `cranelift` | 297.5 | 361.3 | 180 (1.88 MiB) | 1,463,703 | 29,228 | 98 | 13,484,657 | 12,535,840 | 8,451 | 8,253 | 1849/5354/396 | 0.13% |
| e2e_sqlite | `winch` | 297.5 | 256.0 | 251 (1.53 MiB) | 704,382 | 31,244 | 105 | 13,622,895 | 15,625,181 | 8,451 | 8,253 | 1849/5355/396 | 0.04% |
| e2e_quickjs | `cranelift` | 396.5 | 412.5 | 177 (1.88 MiB) | 1,419,163 | 7,010 | 18 | 15,936,140 | 13,380,795 | 5,921 | 5,767 | 342/823/308 | 0.10% |
| e2e_quickjs | `winch` | 396.5 | 288.9 | 268 (1.89 MiB) | 716,328 | 8,439 | 21 | 16,753,538 | 16,098,434 | 5,921 | 5,767 | 342/826/308 | 0.04% |
| e2e_zstd | `cranelift` | 319.7 | 913.9 | 65 (663.5 KiB) | 180,523 | 20,723 | 65 | 6,265,414 | 3,073,178 | 4,736 | 2,803 | 1256/3308/202 | 0.04% |
| e2e_zstd | `winch` | 319.7 | 661.2 | 121 (855.8 KiB) | 113,536 | 21,422 | 67 | 6,426,498 | 3,360,712 | 4,736 | 2,803 | 1256/3319/202 | 0.03% |
| e2e_chess | `cranelift` | 517.6 | 1184.0 | 44 (496.7 KiB) | 322,226 | 9,583 | 19 | 14,605,615 | 17,806,752 | 1,407 | 1,399 | 275/1044/16 | 0.02% |
| e2e_chess | `winch` | 517.6 | 480.1 | 46 (360.5 KiB) | 111,261 | 9,958 | 19 | 16,162,611 | 16,716,083 | 1,407 | 1,399 | 275/1052/16 | 0.00% |
| e2e_transformer | `cranelift` | 261.9 | 745.1 | 64 (384.9 KiB) | 148,819 | 890 | 3 | 1,714,476 | 2,259,378 | 872 | 863 | 824/2931/18 | 1.54% |
| e2e_transformer | `winch` | 261.9 | 382.7 | 79 (380.2 KiB) | 36,255 | 927 | 4 | 1,668,081 | 2,607,873 | 872 | 863 | 824/2961/18 | 0.45% |
| huffman | `cranelift` | 119.3 | 1313.9 | 26 (133.0 KiB) | 59,638 | 107 | 1 | 7,703,277 | 1,976,785 | 452 | 446 | 32/63/12 | 0.00% |
| huffman | `winch` | 119.3 | 692.4 | 32 (156.0 KiB) | 18,384 | 129 | 1 | 7,746,984 | 2,054,889 | 452 | 446 | 32/64/12 | 0.00% |
| json_parse | `cranelift` | 100.4 | 380.3 | 49 (597.4 KiB) | 669,968 | 384 | 4 | 1,959,137 | 3,101,636 | 1,226 | 1,147 | 39/57/38 | 0.22% |
| json_parse | `winch` | 100.4 | 266.2 | 71 (461.9 KiB) | 301,403 | 455 | 5 | 1,945,538 | 4,375,881 | 1,226 | 1,147 | 39/57/38 | 0.10% |
| bytecode_vm | `cranelift` | 102.3 | 547.0 | 18 (104.3 KiB) | 190,746 | 0 | 0 | 3,006,759 | 5,700,343 | 404 | 398 | 14/13/12 | 0.02% |
| bytecode_vm | `winch` | 102.3 | 271.9 | 19 (88.0 KiB) | 47,646 | 0 | 0 | 3,234,974 | 5,926,360 | 404 | 398 | 14/13/12 | 0.01% |
| q8_matmul | `cranelift` | 55.6 | 475.1 | 6 (66.3 KiB) | 604 | 7 | 0 | 1,175,055 | 202 | 349 | 343 | 56/141/12 | 1.12% |
| q8_matmul | `winch` | 55.6 | 507.9 | 12 (69.0 KiB) | 1,660 | 27 | 0 | 1,183,794 | 267 | 349 | 343 | 56/159/12 | 0.38% |

## Top Executed A64 Decoded Ops (from interpreter / block-tier counters)

| Benchmark | Backend | Top 8 Executed Ops (name:share%) |
| --- | --- | --- |
| e2e_sqlite | `cranelift` | `mov`:8.5%, `ldr64_i`:8.5%, `add_i`:7.1%, `bcond_x`:6.0%, `movi`:5.2%, `cbz_x`:4.5%, `ldr32_i`:4.5%, `adds_i`:3.5% |
| e2e_sqlite | `winch` | `mov`:8.7%, `ldr64_i`:8.5%, `add_i`:7.3%, `bcond_x`:5.8%, `movi`:5.1%, `cbz_x`:4.3%, `ldr32_i`:4.1%, `adds_rr`:3.3% |
| e2e_quickjs | `cranelift` | `mov`:14.0%, `add_i`:8.9%, `bcond_x`:8.6%, `adds_i`:7.0%, `ldr64_i`:6.2%, `ldp64`:5.2%, `ldr32_i`:3.9%, `stp64`:3.9% |
| e2e_quickjs | `winch` | `mov`:14.1%, `add_i`:8.6%, `bcond_x`:8.2%, `adds_i`:6.8%, `ldr64_i`:5.9%, `ldp64`:5.3%, `ldr32_i`:3.8%, `stp64`:3.7% |
| e2e_zstd | `cranelift` | `add_i`:8.5%, `add_rr`:7.3%, `bcond_x`:6.7%, `adds_rr`:6.2%, `mov`:5.2%, `adds_i`:5.2%, `bcond`:3.7%, `ldr64_i`:3.2% |
| e2e_zstd | `winch` | `add_i`:8.7%, `add_rr`:7.1%, `bcond_x`:6.7%, `adds_rr`:6.1%, `mov`:5.4%, `adds_i`:5.3%, `bcond`:3.5%, `ldr64_i`:2.9% |
| e2e_chess | `cranelift` | `add_i`:9.8%, `adds_i`:6.2%, `bcond_x`:6.0%, `logic_r`:5.8%, `mov`:5.5%, `ldp64`:5.3%, `movi`:4.1%, `cbz_x`:3.3% |
| e2e_chess | `winch` | `add_i`:8.6%, `bcond_x`:5.9%, `adds_i`:5.9%, `ldp64`:5.7%, `logic_r`:5.6%, `mov`:5.4%, `movi`:4.9%, `op_161`:4.8% |
| e2e_transformer | `cranelift` | `generic`:29.0%, `op_191`:10.9%, `add_i`:6.7%, `adds_i`:5.5%, `ldr_v`:4.2%, `bcond`:3.8%, `op_189`:2.5%, `op_167`:2.5% |
| e2e_transformer | `winch` | `generic`:28.0%, `op_191`:10.7%, `add_i`:6.4%, `adds_i`:5.4%, `op_171`:4.0%, `ldr_v`:4.0%, `bcond`:3.7%, `op_167`:2.5% |
| huffman | `cranelift` | `adds_i`:9.8%, `bcond_x`:9.4%, `add_i`:9.4%, `mov`:8.2%, `adds_rr`:6.2%, `bcond`:5.3%, `ldr32_r`:4.8%, `str32_r`:4.1% |
| huffman | `winch` | `add_i`:11.2%, `bcond_x`:8.9%, `adds_i`:8.8%, `str32_r`:6.8%, `ldr32_r`:6.3%, `mov`:5.8%, `adds_rr`:5.6%, `ldr8_r`:3.8% |
| json_parse | `cranelift` | `add_i`:8.5%, `mov`:7.3%, `adds_i`:6.0%, `bcond_x`:6.0%, `adds_rr`:4.5%, `ldp64`:4.2%, `movi`:4.1%, `csel`:3.6% |
| json_parse | `winch` | `add_i`:8.7%, `mov`:6.5%, `bcond_x`:5.9%, `adds_i`:5.7%, `ldp64`:4.4%, `adds_rr`:4.2%, `movi`:3.9%, `bl`:3.8% |
| bytecode_vm | `cranelift` | `ldr8_i`:20.7%, `ldr64_r`:14.1%, `add_i`:13.4%, `addsub_r`:6.6%, `str64_r`:5.8%, `br`:4.7%, `b`:3.5%, `ldr32_i`:3.4% |
| bytecode_vm | `winch` | `ldr8_i`:20.3%, `ldr64_r`:13.9%, `add_i`:13.4%, `addsub_r`:6.5%, `str64_r`:5.7%, `br`:4.8%, `ldr32_i`:3.3%, `b`:3.2% |
| q8_matmul | `cranelift` | `generic`:28.0%, `op_191`:16.7%, `adds_i`:6.4%, `add_i`:5.0%, `ldr_v`:4.4%, `logic_r`:4.3%, `bcond`:4.2%, `ldr_q_i`:3.3% |
| q8_matmul | `winch` | `generic`:26.1%, `op_191`:14.8%, `adds_i`:6.3%, `add_i`:5.3%, `ldr_v`:4.6%, `logic_r`:4.1%, `bcond`:3.9%, `ldr_q_i`:3.6% |

