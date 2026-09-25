# Crease Pattern JAX Runtime & RAM Benchmark Results

This file contains benchmark results comparing the JAX forward and backward pass runtimes and Resident Set Size (RSS) RAM usage across three crease pattern types (5x5, 9x9, 17x17) under different batch sizes and step counts.

## Hardware/JAX Configuration
- **JAX Device**: cpu
- **Date/Time**: 2026-06-26 15:07:24

## Benchmark Table

| Pattern | Vertices | Edges | Faces | Creases | Batch Size | Steps | Fwd Time (s) | Fwd JIT (s) | Fwd RAM (MB) | Fwd JIT RAM (MB) | Bwd Time (s) | Bwd JIT (s) | Bwd RAM (MB) | Bwd JIT RAM (MB) | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| test5x5.json | 25 | 56 | 40 | 40 | 1 | 10000 | 0.0627 | 0.2788 | 701.2 | 730.4 | 0.4014 | 0.8021 | 901.7 | 901.6 | Success |
| test5x5.json | 25 | 56 | 40 | 40 | 4 | 10000 | 0.1155 | 0.2619 | 736.3 | 753.4 | 0.6247 | 0.9657 | 1493.8 | 1359.8 | Success |
| test5x5.json | 25 | 56 | 40 | 40 | 8 | 10000 | 0.2100 | 0.2447 | 734.7 | 751.5 | 0.9454 | 1.0702 | 2187.2 | 1955.9 | Success |
| test5x5.json | 25 | 56 | 40 | 40 | 16 | 10000 | 0.3670 | 0.2656 | 740.4 | 760.1 | 1.7465 | 1.0582 | 3810.6 | 3153.3 | Success |
| test5x5.json | 25 | 56 | 40 | 40 | 32 | 10000 | 0.7222 | 0.2603 | 739.7 | 760.8 | 3.4776 | 0.9350 | 6991.6 | 5531.1 | Success |
| test9x9.json | 81 | 208 | 176 | 176 | 1 | 10000 | 0.1748 | 0.2367 | 761.9 | 761.9 | 0.6715 | 0.8980 | 1572.0 | 1397.9 | Success |
| test9x9.json | 81 | 208 | 176 | 176 | 4 | 10000 | 0.4289 | 0.3512 | 757.3 | 757.3 | 1.9276 | 0.8272 | 4190.6 | 3316.2 | Success |
| test9x9.json | 81 | 208 | 176 | 176 | 8 | 10000 | 0.7630 | 0.2515 | 761.8 | 761.8 | 3.4020 | 0.9986 | 7593.0 | 5916.7 | Success |
| test9x9.json | 81 | 208 | 176 | 176 | 16 | 10000 | 1.5944 | 0.1863 | 799.5 | 799.5 | 6.5027 | 0.8361 | 15743.6 | 11033.4 | Success |
| test9x9.json | 81 | 208 | 176 | 176 | 32 | 10000 | 3.0921 | 0.3628 | 768.3 | 768.3 | 12.1802 | 0.7719 | 31579.1 | 21269.0 | Success |
| test17x17.json | 289 | 800 | 736 | 736 | 1 | 10000 | 0.4913 | 0.2358 | 802.7 | 802.7 | 2.1235 | 0.8196 | 4274.2 | 3448.9 | Success |
| test17x17.json | 289 | 800 | 736 | 736 | 4 | 10000 | 1.5188 | 0.3584 | 763.0 | 763.0 | 6.4382 | 0.8834 | 17100.3 | 11381.8 | Success |
| test17x17.json | 289 | 800 | 736 | 736 | 8 | 10000 | 3.0423 | 0.1365 | 798.0 | 798.0 | 12.0871 | 0.0000 | 29393.0 | 21965.7 | Success |
| test17x17.json | 289 | 800 | 736 | 736 | 16 | 10000 | 4.9427 | 0.3023 | 805.7 | 805.7 | N/A | N/A | 43117.4 | 43129.6 | Failed (Bwd Run) |
| test17x17.json | 289 | 800 | 736 | 736 | 32 | 10000 | 5.6637 | 0.6281 | 810.5 | 18791.7 | N/A | N/A | N/A | 814.4 | Failed (Bwd Compile) |