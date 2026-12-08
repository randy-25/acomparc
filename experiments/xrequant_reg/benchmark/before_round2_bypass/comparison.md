# XREQUANT register benchmark

All outputs and guards passed. Instruction deltas agree across engines.

Raw timings include configuration, loads, stores, loop control and call/return. No empty-timer subtraction.

Empty timer/call/return: 3 instructions; Wally cycles min/median/max = 7/7/7.

| Mode | N | Backend | Instruction reduction | Wally cycle speedup |
|---|---:|---|---:|---:|
| 2 | 0 | scalar | setup-only | setup-only |
| 2 | 0 | p2 | setup-only | setup-only |
| 2 | 1 | scalar | 1.500x | 0.875x |
| 2 | 1 | p2 | 1.304x | 0.833x |
| 2 | 2 | scalar | 1.654x | 0.875x |
| 2 | 2 | p2 | 1.483x | 1.021x |
| 2 | 3 | scalar | 1.750x | 0.875x |
| 2 | 3 | p2 | 1.600x | 0.984x |
| 2 | 16 | scalar | 2.027x | 0.869x |
| 2 | 16 | p2 | 3.141x | 1.531x |
| 2 | 64 | scalar | 2.126x | 0.880x |
| 2 | 64 | p2 | 3.935x | 1.692x |
| 2 | 257 | scalar | 2.153x | 0.887x |
| 2 | 257 | p2 | 4.203x | 1.747x |
| 2 | 1024 | scalar | 2.159x | 0.884x |
| 2 | 1024 | p2 | 4.295x | 1.764x |
| 4 | 0 | scalar | setup-only | setup-only |
| 4 | 0 | p2 | setup-only | setup-only |
| 4 | 1 | scalar | 1.900x | 1.075x |
| 4 | 1 | p2 | 1.652x | 1.024x |
| 4 | 2 | scalar | 2.192x | 1.125x |
| 4 | 2 | p2 | 1.966x | 1.312x |
| 4 | 3 | scalar | 2.375x | 1.153x |
| 4 | 3 | p2 | 2.171x | 1.297x |
| 4 | 16 | scalar | 2.927x | 1.220x |
| 4 | 16 | p2 | 4.535x | 2.150x |
| 4 | 64 | scalar | 3.101x | 1.250x |
| 4 | 64 | p2 | 5.740x | 2.403x |
| 4 | 257 | scalar | 3.150x | 1.250x |
| 4 | 257 | p2 | 6.149x | 2.463x |
| 4 | 1024 | scalar | 3.162x | 1.250x |
| 4 | 1024 | p2 | 6.292x | 2.493x |
