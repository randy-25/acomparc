# XTile matrix engine

XTile computes a matrix of integer dot products with one blocking `xtile.run` instruction. Software supplies the matrix dimensions, three memory addresses and two zero points. The engine reads A and BT, subtracts the zero points, accumulates products and writes C to memory. Software then adds any bias and applies the required [requantization](xrequant_register_v1.md).

## 1. Calling XTile from C

The [projection implementation](../src/sw/projection.c) uses `xtile_matmul_bt_i8` for both projection and attention workloads. For example, a query projection takes 32 token vectors with 128 features and produces 128 output features per token.

```c
// a[32][128] and weights[128][128] contain signed INT8 values.
// acc[32][128] receives signed INT32 dot products before bias.
xtile_matmul_bt_i8(a, weights, acc, 32, 128, 128, false, input_zp, 0);
```

The three sizes are M, N and K. The Boolean selects INT32 A when true. This helper always uses INT8 BT and requests an 8 × 8 output tile. The last two arguments are the zero points of A and BT.

### Matrix layout and arithmetic

All three matrices use contiguous row-major storage. BT holds the transpose of the mathematical right operand B. Each output feature therefore has a contiguous row of K weights. Projection weights already have this layout, so passing them directly avoids a transpose.

$$
C_{r,c} = \sum_{k=0}^{K-1} (A_{r,k}-Z_a)(BT_{c,k}-Z_b)
$$

| Matrix | Shape | Element at a flat index | Role |
|---|---|---|---|
| A | M × K | `a[r*K + k]` | Input row r |
| BT | N × K | `bt[c*K + k]` | Weights or data for output column c |
| C | M × N | `out[r*N + c]` | Complete dot product, overwriting the previous value |

Use naturally aligned addresses, keep the output separate from both inputs and allocate C using the result width below. Each operand has its own signed type. Its zero point must fit that type.

| A | BT | C | Bytes per output |
|---|---|---|---:|
| INT8 | INT8 | INT32 | 4 |
| INT32 | INT8 | INT64 | 8 |
| INT8 | INT32 | INT64 | 8 |
| INT32 | INT32 | INT64 | 8 |

### Where inference uses XTile

| Operation per transformer block | M | N | K | A × BT element types | Result |
|---|---:|---:|---:|---|---|
| Q, K and V projections, each | 32 | 128 | 128 | INT8 × INT8 | INT32 |
| Attention scores, per head | 32 | 32 | 8 | INT8 × INT8 | INT32 |
| Attention context, per head | 32 | 8 | 32 | INT32 × INT8 | INT64 |
| Attention output projection | 32 | 128 | 128 | INT8 × INT8 | INT32 |
| MLP expansion | 32 | 512 | 128 | INT8 × INT8 | INT32 |
| MLP contraction | 32 | 128 | 512 | INT8 × INT8 | INT32 |

[Attention](../src/sw/attention.c) packs Q and K by head. Each key is already a row of BT for the score product. After softmax, each output feature needs a row of values across tokens, so software transposes V for the context product. It reads the INT64 context results back into the model’s INT32 layout. The two attention products each run once per head across 16 heads.

## 2. Instruction and register interface

XTile exposes five instructions to software.

| Instruction | Input values from CPU registers | Behavior |
|---|---|---|
| `xtile.cfg rs1` | One packed 64-bit configuration value | Retain the configuration for RUN |
| `xtile.set_ab rs1, rs2` | A and BT base addresses | Retain both operand addresses |
| `xtile.set_c rs1` | C base address | Retain the output address |
| `xtile.set_zp rs1, rs2` | A and B zero points | Retain the centering parameters |
| `xtile.run` | None | Fetch, compute, and store the complete configured matrix operation |

The [RV64 wrappers](../src/sw/xtile.h) emit five 32-bit R-type instructions using `.insn r`. All use custom-0 opcode `0x0B`, `funct7 = 0` and `rd = x0`. The source register numbers select ordinary integer registers. Setup instructions copy their values into retained XTile state. RUN reads that state and writes the result through memory.

| Bits | 31–25 | 24–20 | 19–15 | 14–12 | 11–7 | 6–0 |
|---|---|---|---|---|---|---|
| Field | funct7 | rs2 | rs1 | funct3 | rd | opcode |
| Value | 0000000 | varies | varies | operation | 00000 | 0001011 |

| Instruction | funct3 | rs1 | rs2 | Match | Mask |
|---|---|---|---|---|---|
| `xtile.cfg` | 000 | Packed CFG | x0 | `0x0000000B` | `0xFFF07FFF` |
| `xtile.set_ab` | 001 | A base | BT base | `0x0000100B` | `0xFE007FFF` |
| `xtile.set_c` | 010 | C base | x0 | `0x0000200B` | `0xFFF07FFF` |
| `xtile.set_zp` | 011 | Za | Zb | `0x0000300B` | `0xFE007FFF` |
| `xtile.run` | 100 | x0 | x0 | `0x0000400B` | `0xFFFFFFFF` |

A word matches when `(word & mask) == match`. For example, `.insn r 0x0b, 1, 0, x0, a0, a1` copies the pointers in `a0` and `a1` into the A and BT base registers. The CPU can reuse those general-purpose registers after setup. SET_ZP takes the signed low 32 bits of each source.

### Packing the 64-bit configuration register

| Bits | Field | Width | Description |
|---|---|---:|---|
| `[63:38]` | RESERVED | 26 bits | Must be zero |
| `[37:28]` | K | 10 bits | Reduction length, stored directly |
| `[27:18]` | N | 10 bits | Number of output columns, stored directly |
| `[17:8]` | M | 10 bits | Number of output rows, stored directly |
| `[7:5]` | TILE_COLUMN | 3 bits | Active tile columns minus one; encodes 1–8 columns |
| `[4:2]` | TILE_ROWS | 3 bits | Active tile rows minus one; encodes 1–8 rows |
| `[1]` | B_TYPE | 1 bit | `0`: signed INT8; `1`: signed INT32 |
| `[0]` | A_TYPE | 1 bit | `0`: signed INT8; `1`: signed INT32 |

### Full Command Example to run XTILE

For the query projection in Section 1, CFG selects INT8 inputs, an 8 × 8 tile and dimensions M = 32, N = 128 and K = 128. The following example expands the call to `xtile_matmul_bt_i8` using the cache helpers defined in [projection.c](../src/sw/projection.c). The byte counts assume `weights` contains INT8 values and `acc` holds INT32 results.

```c
xtile_cfg(UINT64_C(0x00000008020020FC));
xtile_set_ab(a, weights);
xtile_set_c(acc);
xtile_set_zp(input_zp, 0);

#if defined(XTILE_DMA_CACHE_SYNC) && XTILE_DMA_CACHE_SYNC
    dma_fence();
    clean_dma_input(a, 32 * 128 * sizeof(int8_t));
    clean_dma_input(weights, 128 * 128 * sizeof(int8_t));
    flush_dma_output(acc, 32 * 128 * sizeof(int32_t));
    dma_fence();
#endif

xtile_run();

#if defined(XTILE_DMA_CACHE_SYNC) && XTILE_DMA_CACHE_SYNC
    dma_fence();
    invalidate_dma_output(acc, 32 * 128 * sizeof(int32_t));
    dma_fence();
#endif
```

Initialize all four setup groups after reset. The project helper writes all four on every call. RUN blocks until completion or fault. The inline assembly’s `memory` clobber constrains compiler reordering. The cache operations above make the CPU and DMA updates visible to each other.

### Sharing memory with CV-Wally

The XTile DMA bypasses the CPU data cache. The SoC passes the low `P.PA_BITS` of each base address to the DMA, so the buffers must be accessible at those physical addresses. If the CPU has modified A or BT only in its cache, the DMA can read stale inputs from memory. After RUN, a cached copy of C can hide the DMA result from the CPU.

The cached CV-Wally build requires the RISC-V `Zicbom` extension to execute cache block management instructions (`cbo.clean`, `cbo.flush`, and `cbo.inval`). These operations are enabled through `XTILE_DMA_CACHE_SYNC=1`. The Spike build disables cache maintenance. Both configurations below use signature reporting (`REPORT=signature`).

| Execution environment | Compiler ISA (`-march`) | DMA cache synchronization |
|---|---|---|
| Spike | `rv64imc_zicsr_zifencei` | Disabled |
| CV-Wally Verilator | `rv64imc_zicsr_zifencei_zicbom` | Enabled |

Each helper rounds the starting address down to a 64-byte boundary and visits every cache block that overlaps the buffer. The helper `dma_fence()` emits `fence iorw, iorw` to order memory and I/O operations. This fence alone cannot write back dirty data or invalidate stale cache blocks.

| When | Operation | Purpose |
|---|---|---|
| Before RUN | Fence, then `cbo.clean` on A and BT | Write back dirty input blocks so the DMA reads current values. |
| Before RUN | `cbo.flush` on C, then fence | Write back and invalidate old output blocks. This preserves unrelated dirty bytes sharing the first or last block and prevents a later eviction from overwriting the DMA result. |
| During RUN | `xtile_run()` | The DMA reads A and BT and writes C. A successful RUN returns after the stores complete. |
| After RUN | Fence, then `cbo.inval` on C, then fence | Discard cached copies of C so subsequent CPU loads see the DMA result. |

For example, the input helper issues one `cbo.clean` per block. The output helpers use the same loop with `cbo.flush` and `cbo.inval`.

```c
#define DMA_CACHE_BLOCK_BYTES 64u

static inline uintptr_t cache_block_start(const void *buffer)
{
    return (uintptr_t)buffer & ~(uintptr_t)(DMA_CACHE_BLOCK_BYTES - 1u);
}

static inline void dma_fence(void)
{
    __asm__ volatile ("fence iorw, iorw" ::: "memory");
}

static void clean_dma_input(const void *buffer, size_t bytes)
{
    const uintptr_t end = (uintptr_t)buffer + bytes;
    for (uintptr_t block = cache_block_start(buffer); block < end;
         block += DMA_CACHE_BLOCK_BYTES) {
        __asm__ volatile ("cbo.clean (%0)" :: "r"(block) : "memory");
    }
}
```

## 3. Hardware architecture

![XTile setup and control, shared AHB path, operand buffers, centering, array and C writeback](diagrams/xtile_architecture.png)

### Blocking execution

The [core](../cvw_custom/modified/src/wally/wallypipelinedcore.sv) has a four-state handshake for RUN. In `XT_RUN_IDLE` it stalls a pending RUN until it can issue one start pulse safely. `XT_RUN_WAIT` holds the instruction while the engine runs. `XT_RUN_FINISH` releases the stall after success. `XT_RUN_FAULT` holds the fault until the trap is taken. The separate controller below schedules the actual matrix work.

## 4. Tile controller FSM

The [tile controller](../src/hw/xtile/xtile_controller.sv) clears the accumulators once per output tile and keeps the partial sums across K chunks. Reset enters `S_IDLE`. Read each row’s conditions from top to bottom and take the first matching transition. If no condition matches, the controller stays in the current state. An invalid state enters `S_ERROR`.

| State | Action | Transition condition | Next state |
|---|---|---|---|
| `S_IDLE` | Wait for RUN. | `i_start` asserted | `S_CHECK` |
| `S_CHECK` | Check shape, types, alignment, buffer capacity, limits and zero points. | 1. Any check fails<br>2. All checks pass | 1. `S_ERROR`<br>2. `S_SETUP_TILE` |
| `S_SETUP_TILE` | Select active rows and columns and check whether the A strip fits. | 1. Either dimension is zero<br>2. Both are nonzero | 1. `S_ERROR`<br>2. `S_CLEAR_ACC` |
| `S_CLEAR_ACC` | Clear the sums for this output tile. | Always | `S_SETUP_CHUNK` |
| `S_SETUP_CHUNK` | Select up to eight remaining K elements. | 1. Chunk depth is zero<br>2. Reuse enabled and A strip valid<br>3. Otherwise | 1. `S_ERROR`<br>2. `S_LOAD_BT`<br>3. `S_LOAD_A` |
| `S_LOAD_A` | Request an A strip or chunk. | DMA accepts the command | `S_WAIT_A` |
| `S_WAIT_A` | Wait for the A read. | 1. DMA error<br>2. DMA done | 1. `S_ERROR`<br>2. `S_LOAD_BT` |
| `S_LOAD_BT` | Request the BT chunk. | DMA accepts the command | `S_WAIT_BT` |
| `S_WAIT_BT` | Wait for the BT read. | 1. DMA error<br>2. DMA done | 1. `S_ERROR`<br>2. `S_FEED` |
| `S_FEED` | Stagger A and BT inputs into the array. | Final feed cycle (`w_feed_last`) | `S_DRAIN` |
| `S_DRAIN` | Let the remaining products reach the accumulators. | Final drain cycle (`w_drain_last`) | `S_ADVANCE_K` |
| `S_ADVANCE_K` | Check overflow and advance the K offset. | 1. Array overflow<br>2. More K elements remain<br>3. Otherwise | 1. `S_ERROR`<br>2. `S_SETUP_CHUNK`<br>3. `S_CAPTURE_C` |
| `S_CAPTURE_C` | Capture the active sums in the C buffer if valid. | 1. Array overflow<br>2. No overflow | 1. `S_ERROR`<br>2. `S_STORE_C` |
| `S_STORE_C` | Request a strided C tile write. | 1. Array overflow<br>2. DMA accepts the command | 1. `S_ERROR`<br>2. `S_WAIT_C` |
| `S_WAIT_C` | Wait for the C write. | 1. DMA error<br>2. DMA done | 1. `S_ERROR`<br>2. `S_ADVANCE_TILE` |
| `S_ADVANCE_TILE` | Move right across C, then start the next row group. | 1. More tile columns or rows remain<br>2. Last tile complete | 1. `S_SETUP_TILE`<br>2. `S_DONE` |
| `S_DONE` | Assert `o_done` for one cycle. | Always | `S_IDLE` |
| `S_ERROR` | Assert `o_error` for one cycle. | Always | `S_IDLE` |

The DMA accepts a command when `o_dma_valid && i_dma_ready` is true. The wait states check `i_dma_error` before `i_dma_done`. The controller keeps `o_busy` high in every state except `S_IDLE`, including the cycle that reports completion or error.

## 5. RTL Implementation

| SystemVerilog file | Function |
|---|---|
| [xtile_decoder.sv](../src/hw/xtile/xtile_decoder.sv) | Decodes the five XTile instructions and identifies the CPU source registers they use. |
| [xtile_top.sv](../src/hw/xtile/xtile_top.sv) | Connects the controller, DMA, buffers and array. Routes buffer handshakes and subtracts zero points from input lanes. |
| [xtile_cfg_reg.sv](../src/hw/xtile/xtile_cfg_reg.sv) | Stores the 64-bit configuration, exposes its fields and records whether software wrote it. |
| [xtile_controller.sv](../src/hw/xtile/xtile_controller.sv) | Schedules output tiles and K chunks, computes DMA commands and controls operand timing and result capture. |
| [xtile_dma.sv](../src/hw/xtile/xtile_dma.sv) | Transfers strided matrix rows between memory and local buffers using individual AHB transactions. |
| [xtile_ahb_arbiter.sv](../src/hw/xtile/xtile_ahb_arbiter.sv) | Selects the CPU or DMA as the AHB master and routes the bus response to the owner. |
| [xtile_operand_buffer.sv](../src/hw/xtile/xtile_operand_buffer.sv) | Implements the shared storage and signed lane reads used by the A and BT buffers. |
| [xtile_a_buffer.sv](../src/hw/xtile/xtile_a_buffer.sv) | Configures the operand buffer for A strips or chunks and supplies one lane per array row. |
| [xtile_bt_buffer.sv](../src/hw/xtile/xtile_bt_buffer.sv) | Configures the operand buffer for BT chunks and supplies one lane per array column. |
| [xtile_array.sv](../src/hw/xtile/xtile_array.sv) | Connects 64 processing elements in an 8 × 8 array, forwards operands and combines overflow flags. |
| [single_pe.sv](../src/hw/xtile/single_pe.sv) | Multiplies centered operands, accumulates valid products into a signed 64-bit sum and flags overflow. |
| [xtile_c_buffer.sv](../src/hw/xtile/xtile_c_buffer.sv) | Captures the active array results and supplies INT32 or INT64 output data to the DMA. |

## 6. Spike and RTL behavior

The [Spike CFG handler](../spike_custom/modified/riscv/insns/xtile_cfg.h) and [RUN handler](../spike_custom/modified/riscv/insns/xtile_run.h) provide the functional model. Spike accesses target memory through its MMU. The RTL uses the DMA and shared bus described above.

| Condition | Spike behavior | CV-Wally implementation |
|---|---|---|
| Reserved CFG bits or zero dimensions | Rejects invalid CFG on write | Stores CFG. RUN checks dimensions. Software must keep reserved bits zero. |
| Missing setup | RUN requires all four setup groups | The controller sees `cfg_written`. The SoC’s AB, C and ZP validity flags are outside that check. Initialize all groups explicitly. |
| Invalid INT8 zero point | Illegal instruction, cause 2 | RUN fails the controller checks. |
| Arithmetic overflow | Custom cause 24 | The controller signals error to the core. |
| Unmapped input or output in the memory tests | Load access fault 5 or store access fault 7 | A DMA bus error reaches the controller through the corresponding wait state. |
