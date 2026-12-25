# kwemu `-Dkwemu-stats` X-Ray Profile

- **Timestamp**: 2026-12-25T21:47:13.105Z
- **Args mode**: bench_args | **Extra Wasmtime flags**: `(none)`

## JIT Execution, Hand-backs, Region Hops & TLB Walks

| Benchmark | Backend | Minsns | MIPS | Compiles | Entries | Handbacks | HB/M | RegionHops | Chained | SlowLk | Decoded | Walks r/w/x | Generic % |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| e2e_sqlite | `cranelift` | 297.5 | 378.8 | 176 (1.66 MiB) | 1,101,643 | 21,013 | 71 | 13,560,622 | 13,468,629 | 8,450 | 8,252 | 1849/5354/396 | 0.04% |
| e2e_sqlite | `winch` | 297.5 | 255.6 | 237 (1.59 MiB) | 615,360 | 32,301 | 109 | 14,585,095 | 14,880,641 | 8,451 | 8,253 | 1849/5355/396 | 0.04% |
| e2e_quickjs | `cranelift` | 396.5 | 424.2 | 184 (1.78 MiB) | 1,200,828 | 6,398 | 16 | 16,502,391 | 13,629,914 | 5,921 | 5,767 | 342/823/308 | 0.03% |
| e2e_quickjs | `winch` | 396.5 | 293.3 | 260 (1.88 MiB) | 682,800 | 8,432 | 21 | 17,083,323 | 15,870,784 | 5,921 | 5,767 | 342/826/308 | 0.04% |
| e2e_zstd | `cranelift` | 319.7 | 870.2 | 73 (737.1 KiB) | 165,662 | 20,926 | 65 | 5,812,939 | 3,232,849 | 4,736 | 2,803 | 1256/3308/202 | 0.03% |
| e2e_zstd | `winch` | 319.7 | 682.2 | 120 (846.5 KiB) | 121,520 | 21,413 | 67 | 6,523,695 | 3,379,034 | 4,736 | 2,803 | 1256/3319/202 | 0.03% |
| e2e_chess | `cranelift` | 517.6 | 1231.6 | 42 (492.0 KiB) | 180,197 | 9,421 | 18 | 16,834,355 | 16,214,728 | 1,407 | 1,399 | 275/1044/16 | 0.00% |
| e2e_chess | `winch` | 517.6 | 519.6 | 43 (333.8 KiB) | 93,874 | 9,628 | 19 | 16,540,497 | 16,194,100 | 1,407 | 1,399 | 275/1052/16 | 0.00% |
| e2e_transformer | `cranelift` | 261.9 | 956.6 | 76 (458.5 KiB) | 50,644 | 1,435 | 5 | 1,457,619 | 2,797,111 | 872 | 863 | 824/2949/18 | 0.44% |
| e2e_transformer | `winch` | 261.9 | 446.4 | 81 (380.9 KiB) | 45,891 | 929 | 4 | 1,674,721 | 2,582,789 | 872 | 863 | 824/2961/18 | 0.45% |
| huffman | `cranelift` | 119.3 | 1305.2 | 26 (127.4 KiB) | 49,061 | 107 | 1 | 7,773,138 | 1,928,192 | 452 | 446 | 32/63/12 | 0.00% |
| huffman | `winch` | 119.3 | 747.2 | 32 (150.9 KiB) | 18,384 | 129 | 1 | 7,816,598 | 1,985,274 | 452 | 446 | 32/64/12 | 0.00% |
| json_parse | `cranelift` | 100.4 | 442.7 | 53 (570.9 KiB) | 398,590 | 410 | 4 | 2,176,982 | 3,630,130 | 1,226 | 1,147 | 39/57/38 | 0.04% |
| json_parse | `winch` | 100.4 | 313.3 | 67 (452.4 KiB) | 244,931 | 464 | 5 | 2,304,158 | 4,144,219 | 1,226 | 1,147 | 39/57/38 | 0.09% |
| bytecode_vm | `cranelift` | 102.3 | 656.9 | 17 (118.7 KiB) | 120,473 | 0 | 0 | 4,259,096 | 4,608,823 | 404 | 398 | 14/13/12 | 0.01% |
| bytecode_vm | `winch` | 102.3 | 355.8 | 21 (103.4 KiB) | 47,657 | 0 | 0 | 5,148,635 | 4,015,080 | 404 | 398 | 14/13/12 | 0.01% |
| q8_matmul | `cranelift` | 55.6 | 626.6 | 10 (79.5 KiB) | 1,549 | 26 | 0 | 1,183,794 | 203 | 349 | 343 | 56/158/12 | 0.43% |
| q8_matmul | `winch` | 55.6 | 591.1 | 12 (68.5 KiB) | 1,660 | 27 | 0 | 1,183,794 | 267 | 349 | 343 | 56/159/12 | 0.39% |

## Top Executed A64 Decoded Ops (from interpreter / block-tier counters)

| Benchmark | Backend | Top 8 Executed Ops (name:share%) |
| --- | --- | --- |
| e2e_sqlite | `cranelift` | `mov`:8.6%, `ldr64_i`:8.5%, `add_i`:7.2%, `bcond_x`:6.2%, `movi`:5.3%, `ldr32_i`:4.6%, `cbz_x`:4.5%, `adds_i`:3.5% |
| e2e_sqlite | `winch` | `ldr64_i`:8.3%, `mov`:8.3%, `add_i`:7.4%, `bcond_x`:6.0%, `movi`:5.0%, `cbz_x`:4.3%, `ldr32_i`:4.1%, `adds_i`:3.3% |
| e2e_quickjs | `cranelift` | `mov`:13.9%, `add_i`:8.9%, `bcond_x`:8.7%, `adds_i`:7.1%, `ldr64_i`:6.4%, `ldp64`:5.3%, `ldr32_i`:4.0%, `stp64`:3.9% |
| e2e_quickjs | `winch` | `mov`:13.8%, `add_i`:8.7%, `bcond_x`:8.5%, `adds_i`:6.8%, `ldr64_i`:6.0%, `ldp64`:4.9%, `ldr32_i`:3.9%, `stp64`:3.8% |
| e2e_zstd | `cranelift` | `add_i`:8.2%, `add_rr`:7.4%, `bcond_x`:7.0%, `adds_rr`:6.4%, `adds_i`:5.5%, `mov`:5.4%, `bcond`:3.7%, `ubfm`:3.1% |
| e2e_zstd | `winch` | `add_i`:8.6%, `add_rr`:7.1%, `bcond_x`:6.8%, `adds_rr`:6.1%, `mov`:5.4%, `adds_i`:5.4%, `bcond`:3.5%, `ldr64_i`:2.9% |
| e2e_chess | `cranelift` | `add_i`:8.4%, `bcond_x`:7.8%, `adds_i`:6.9%, `logic_r`:6.3%, `ldp64`:5.6%, `movi`:5.4%, `mov`:4.7%, `ldr32_r`:3.2% |
| e2e_chess | `winch` | `add_i`:7.7%, `bcond_x`:6.9%, `adds_i`:6.7%, `logic_r`:5.3%, `op_161`:5.2%, `movi`:5.1%, `mov`:5.0%, `ldp64`:4.8% |
| e2e_transformer | `cranelift` | `generic`:26.4%, `op_191`:9.2%, `add_i`:7.3%, `adds_i`:5.7%, `bcond`:4.8%, `op_171`:4.1%, `ldr_v`:4.0%, `op_189`:2.5% |
| e2e_transformer | `winch` | `generic`:27.8%, `op_191`:10.4%, `add_i`:6.4%, `adds_i`:5.3%, `ldr_v`:4.1%, `op_171`:4.1%, `bcond`:3.7%, `op_167`:2.6% |
| huffman | `cranelift` | `bcond_x`:9.7%, `adds_i`:9.7%, `add_i`:9.0%, `mov`:7.8%, `adds_rr`:6.4%, `bcond`:5.1%, `ldr32_r`:4.9%, `str32_r`:4.2% |
| huffman | `winch` | `add_i`:11.2%, `bcond_x`:8.9%, `adds_i`:8.8%, `str32_r`:6.8%, `ldr32_r`:6.3%, `mov`:5.8%, `adds_rr`:5.6%, `ldr8_r`:3.8% |
| json_parse | `cranelift` | `add_i`:9.0%, `bcond_x`:6.8%, `mov`:6.8%, `adds_i`:6.8%, `adds_rr`:5.2%, `ldp64`:4.5%, `movi`:4.3%, `csel`:3.7% |
| json_parse | `winch` | `add_i`:8.3%, `mov`:6.2%, `adds_i`:5.9%, `bcond_x`:5.8%, `ldp64`:4.3%, `adds_rr`:4.2%, `movi`:3.9%, `bl`:3.7% |
| bytecode_vm | `cranelift` | `ldr8_i`:19.8%, `add_i`:14.5%, `ldr64_r`:13.2%, `addsub_r`:7.5%, `str64_r`:5.7%, `br`:5.5%, `ldr32_i`:3.4%, `adds_i`:3.3% |
| bytecode_vm | `winch` | `ldr8_i`:20.3%, `ldr64_r`:13.8%, `add_i`:13.3%, `addsub_r`:6.4%, `str64_r`:5.7%, `br`:4.7%, `b`:3.3%, `ldr32_i`:3.3% |
| q8_matmul | `cranelift` | `generic`:23.5%, `op_191`:13.5%, `adds_i`:7.4%, `add_i`:6.5%, `bcond`:5.5%, `logic_r`:4.7%, `ldr_q_r`:4.7%, `ldr_v`:4.0% |
| q8_matmul | `winch` | `generic`:25.9%, `op_191`:15.3%, `adds_i`:6.3%, `add_i`:5.2%, `ldr_v`:4.5%, `logic_r`:4.0%, `bcond`:3.9%, `ldr_q_i`:3.5% |

