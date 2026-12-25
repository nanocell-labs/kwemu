# kwemu `-Dkwemu-stats` X-Ray Profile

- **Timestamp**: 2026-12-25T18:41:23.989Z
- **Args mode**: bench_args | **Extra Wasmtime flags**: `(none)`

## JIT Execution, Hand-backs, Region Hops & TLB Walks

| Benchmark | Backend | Minsns | MIPS | Compiles | Entries | Handbacks | HB/M | RegionHops | Chained | SlowLk | Decoded | Walks r/w/x | Generic % |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| e2e_sqlite | `cranelift` | 297.5 | 158.3 | 178 (1.44 MiB) | 14,082,223 | 26,786 | 90 | 13,025,863 | 0 | 8,451 | 8,253 | 3403/5355/396 | 0.13% |
| e2e_sqlite | `winch` | 297.5 | 95.3 | 277 (1.26 MiB) | 18,806,670 | 32,614 | 110 | 10,788,020 | 0 | 8,451 | 8,253 | 3403/5356/396 | 0.05% |
| e2e_quickjs | `cranelift` | 396.5 | 205.1 | 169 (1.31 MiB) | 15,392,025 | 7,006 | 18 | 15,188,010 | 0 | 5,921 | 5,767 | 342/823/308 | 0.11% |
| e2e_quickjs | `winch` | 396.5 | 115.4 | 281 (1.41 MiB) | 19,506,598 | 7,923 | 20 | 13,720,484 | 0 | 5,921 | 5,767 | 342/826/308 | 0.05% |
| e2e_zstd | `cranelift` | 319.7 | 348.5 | 63 (600.3 KiB) | 3,319,064 | 183,610 | 574 | 5,657,736 | 0 | 4,736 | 2,803 | 298449/3854/202 | 0.05% |
| e2e_zstd | `winch` | 319.7 | 279.5 | 123 (702.8 KiB) | 4,062,205 | 197,794 | 619 | 5,407,477 | 0 | 4,736 | 2,803 | 298449/3865/202 | 0.04% |
| e2e_chess | `cranelift` | 517.6 | 399.5 | 36 (337.9 KiB) | 18,420,883 | 8,878 | 17 | 14,008,622 | 0 | 1,407 | 1,399 | 275/1044/16 | 0.02% |
| e2e_chess | `winch` | 517.6 | 149.5 | 45 (245.9 KiB) | 22,692,840 | 9,800 | 19 | 10,069,607 | 0 | 1,407 | 1,399 | 275/1052/16 | 0.01% |
| e2e_transformer | `cranelift` | 261.9 | 382.4 | 64 (322.9 KiB) | 2,506,642 | 889 | 3 | 1,517,531 | 0 | 872 | 863 | 830/2934/18 | 1.57% |
| e2e_transformer | `winch` | 261.9 | 259.2 | 82 (368.4 KiB) | 2,961,414 | 927 | 4 | 1,288,918 | 0 | 872 | 863 | 830/2964/18 | 0.46% |
| huffman | `cranelift` | 119.3 | 250.1 | 24 (98.9 KiB) | 9,371,409 | 104 | 1 | 119,081 | 0 | 452 | 446 | 32/63/12 | 0.00% |
| huffman | `winch` | 119.3 | 393.9 | 30 (105.3 KiB) | 1,587,880 | 129 | 1 | 8,238,387 | 0 | 452 | 446 | 32/64/12 | 0.00% |
| json_parse | `cranelift` | 100.4 | 186.3 | 43 (337.7 KiB) | 3,239,278 | 357 | 4 | 2,142,686 | 0 | 1,226 | 1,147 | 39/57/38 | 0.28% |
| json_parse | `winch` | 100.4 | 119.7 | 81 (384.1 KiB) | 4,675,968 | 456 | 5 | 1,740,125 | 0 | 1,226 | 1,147 | 39/57/38 | 0.16% |
| bytecode_vm | `cranelift` | 102.3 | 303.8 | 12 (109.2 KiB) | 3,770,993 | 0 | 0 | 5,126,855 | 0 | 404 | 398 | 14/13/12 | 0.02% |
| bytecode_vm | `winch` | 102.3 | 144.0 | 17 (80.2 KiB) | 6,326,613 | 0 | 0 | 2,866,968 | 0 | 404 | 398 | 14/13/12 | 0.01% |
| q8_matmul | `cranelift` | 55.6 | 227.5 | 7 (88.9 KiB) | 1,139,417 | 7 | 0 | 36,444 | 0 | 349 | 343 | 59/144/12 | 1.11% |
| q8_matmul | `winch` | 55.6 | 231.9 | 14 (109.8 KiB) | 919,716 | 27 | 0 | 266,005 | 0 | 349 | 343 | 59/162/12 | 0.36% |

## Top Executed A64 Decoded Ops (from interpreter / block-tier counters)

| Benchmark | Backend | Top 8 Executed Ops (name:share%) |
| --- | --- | --- |
| e2e_sqlite | `cranelift` | `mov`:9.0%, `ldr64_i`:8.2%, `add_i`:7.3%, `bcond_x`:5.9%, `movi`:5.5%, `ldr32_i`:4.3%, `cbz_x`:4.3%, `adds_i`:3.5% |
| e2e_sqlite | `winch` | `mov`:8.9%, `ldr64_i`:8.3%, `add_i`:7.7%, `bcond_x`:5.8%, `movi`:5.2%, `cbz_x`:4.5%, `ldr32_i`:4.1%, `adds_i`:3.2% |
| e2e_quickjs | `cranelift` | `mov`:14.2%, `add_i`:8.8%, `bcond_x`:8.5%, `adds_i`:7.0%, `ldr64_i`:6.2%, `ldp64`:5.3%, `stp64`:3.8%, `ldr32_i`:3.8% |
| e2e_quickjs | `winch` | `mov`:14.5%, `add_i`:8.3%, `bcond_x`:8.1%, `adds_i`:6.7%, `ldr64_i`:5.9%, `ldp64`:5.8%, `ldr32_i`:3.6%, `stp64`:3.5% |
| e2e_zstd | `cranelift` | `add_i`:8.0%, `add_rr`:7.8%, `bcond_x`:6.8%, `adds_rr`:6.7%, `mov`:5.0%, `adds_i`:4.9%, `bcond`:3.8%, `ldr32_r`:3.8% |
| e2e_zstd | `winch` | `add_rr`:8.3%, `add_i`:7.4%, `adds_rr`:7.2%, `bcond_x`:7.0%, `mov`:5.5%, `adds_i`:4.4%, `ldr32_r`:4.1%, `ldr64_i`:3.7% |
| e2e_chess | `cranelift` | `add_i`:9.5%, `bcond_x`:7.1%, `adds_i`:6.7%, `logic_r`:5.7%, `mov`:5.7%, `ldp64`:4.4%, `movi`:4.1%, `cbz_x`:3.3% |
| e2e_chess | `winch` | `add_i`:7.8%, `bcond_x`:6.6%, `adds_i`:6.0%, `mov`:6.0%, `movi`:5.3%, `ldp64`:5.2%, `logic_r`:5.1%, `op_161`:4.1% |
| e2e_transformer | `cranelift` | `generic`:29.0%, `op_191`:11.0%, `add_i`:6.2%, `adds_i`:5.4%, `ldr_v`:4.1%, `bcond`:3.6%, `op_189`:2.4%, `op_167`:2.4% |
| e2e_transformer | `winch` | `generic`:28.4%, `op_191`:11.0%, `add_i`:5.8%, `adds_i`:5.0%, `ldr_v`:3.9%, `bcond`:3.4%, `op_167`:2.5%, `ldp_q`:2.1% |
| huffman | `cranelift` | `bcond_x`:9.7%, `adds_i`:9.6%, `add_i`:9.3%, `mov`:8.0%, `adds_rr`:6.4%, `bcond`:5.2%, `ldr32_r`:5.0%, `str32_r`:4.0% |
| huffman | `winch` | `add_i`:11.2%, `bcond_x`:8.9%, `adds_i`:8.7%, `str32_r`:6.7%, `ldr32_r`:6.3%, `mov`:6.0%, `adds_rr`:5.6%, `ldr8_r`:3.8% |
| json_parse | `cranelift` | `add_i`:8.6%, `mov`:7.0%, `bcond_x`:6.1%, `adds_i`:5.5%, `ldp64`:5.1%, `adds_rr`:4.4%, `movi`:4.3%, `bl`:3.7% |
| json_parse | `winch` | `add_i`:7.9%, `mov`:6.4%, `bcond_x`:5.8%, `bl`:5.6%, `adds_i`:5.3%, `ldp64`:4.7%, `adds_rr`:3.9%, `movi`:3.9% |
| bytecode_vm | `cranelift` | `ldr8_i`:20.7%, `ldr64_r`:14.1%, `add_i`:13.4%, `addsub_r`:6.6%, `str64_r`:5.8%, `br`:4.7%, `b`:3.5%, `ldr32_i`:3.4% |
| bytecode_vm | `winch` | `ldr8_i`:20.5%, `ldr64_r`:14.3%, `add_i`:14.2%, `addsub_r`:6.8%, `str64_r`:5.9%, `br`:5.3%, `ldr32_i`:3.6%, `b`:2.8% |
| q8_matmul | `cranelift` | `generic`:28.1%, `op_191`:16.8%, `adds_i`:6.4%, `add_i`:5.0%, `ldr_v`:4.4%, `logic_r`:4.3%, `bcond`:4.2%, `ldr_q_i`:3.3% |
| q8_matmul | `winch` | `generic`:26.6%, `op_191`:15.7%, `adds_i`:6.5%, `add_i`:5.4%, `ldr_v`:4.7%, `logic_r`:4.1%, `bcond`:4.0%, `ldr_q_i`:3.6% |

