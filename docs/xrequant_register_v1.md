# Register-based XRequant v1

XRequant rescales signed integers between inference operations. Software sets the mode, shift and zero points, then supplies the input and multiplier in RV64 registers. A scalar instruction returns one converted value. A packed instruction (P2) returns two INT8 values. The CPU loads the inputs and stores the results.

## 1. Calling XRequant from C

After a query projection, [XTile](xtile.md) writes INT32 dot products to memory and software adds the bias. The next stage needs INT8 values. The [Block 0 implementation](../src/sw/blocks/block0.c) converts all 32 × 128 query elements using one set of parameters.

```c
requantize_i32_to_i8(accumulator, q_output, elements,
                     BLOCK0_Q_MULTIPLIER, BLOCK0_QKV_REQUANT_SHIFT,
                     BLOCK0_Q_OUTPUT_ZERO_POINT);
```

The [C implementation](../src/sw/requantization.c) writes CFG and the zero points once per nonempty call. It packs adjacent INT32 inputs in pairs and handles an odd final element with the scalar instruction. For 4,096 query elements, this takes two setup instructions and 2,048 P2 instructions. The CPU also executes loads, packing, stores and loop control.

### Where inference uses XRequant

| Mode | C function | Conversion | Example in Block 0 |
|---:|---|---|---|
| 0 | `requantize_shift_i64_to_i32` | INT64 → INT32 | LayerNorm square and normalization shifts |
| 1 | `requantize_i64_to_i8` | INT64 → INT8 | LayerNorm output and wide GELU intermediates |
| 2 | `requantize_i32_to_i8` | INT32 → INT8 | Q, K and V projections, attention context and MLP outputs |
| 3 | `requantize_i8_to_i32` | INT8 → INT32 | Rescaling a residual branch before addition |
| 4 | `requantize_two_round_i32_to_i8` | INT32 → INT8 | Final GELU product with two rounding steps |

Use separate input and output buffers. The pair loop accepts naturally aligned INT32 inputs and byte-aligned INT8 outputs. A zero count returns immediately. [Makefile.xreqr](../tests/sw/full/Makefile.xreqr) selects these routines with `BACKEND=xreqr` for scalar projections or `BACKEND=xtile-xreqr` for XTile projections.

### Arithmetic and rounding

Let `x` be the signed input, `m` the signed multiplier in `rs2`, `s` the configured shift and `zin` and `zout` the retained zero points. The first rounding operation adds half a step before an arithmetic right shift. Exact ties go toward positive infinity, so 3/2 rounds to 2 and −3/2 rounds to −1.

$$
R_{+}(v,s)=\left\lfloor\frac{v+2^{s-1}}{2^s}\right\rfloor
$$

Mode 4 applies a second rounding operation with ties away from zero. For a positive shift, −3/2 rounds to −2. A shift of zero leaves the first result unchanged.

$$
R_{\mathrm{away}}(v,s)=\begin{cases}
v & s=0 \\
\operatorname{sgn}(v)\left\lfloor\dfrac{|v|+2^{s-1}}{2^s}\right\rfloor & s>0
\end{cases}
$$

| Mode | Value before the output range check | Required parameters | Result |
|---:|---|---|---|
| 0 | `Rplus(x, s)` | Both zero points zero, multiplier ignored | Checked INT32 |
| 1 | `Rplus(x × m, s) + zout` | `zin = 0` | Clamped INT8 |
| 2 | `Rplus(x × m, s) + zout` | `zin = 0` | Clamped INT8 |
| 3 | `Rplus((x − zin) × m, s)` | `zout = 0` | Checked INT32 |
| 4 | `Raway(Rplus(x × m, 31), s) + zout` | `zin = 0` and `1 ≤ m ≤ 2³¹ − 1` | Clamped INT8 |

`Rplus` and `Raway` denote the two operations above. Modes 1–3 accept a signed INT64 multiplier. INT8 results saturate to [−128, 127]. An out-of-range INT32 result raises an arithmetic fault. The product, first rounding addition and applicable output zero-point addition must each fit signed INT64 before any narrowing.

**Why mode 4 rounds twice.** With `x = 1`, `m = 2³⁰`, `s = 1` and `zout = 0`, the first round produces 1 and the second round also produces 1. Combining both shifts into a single 32-bit shift with one rounding would produce 0. XRequant performs both steps within each lane of one instruction.

## 2. Instruction and register interface

The [RV64 wrappers](../src/sw/xrequant_reg.h) use `.insn r` to emit the four instructions below. The mnemonics describe the operations. The assembler only needs to encode the R-type fields.

| Instruction | Inputs | Effect |
|---|---|---|
| `xrequant.cfg rs1` | Packed 64-bit configuration | Validate and retain the mode and shift |
| `xrequant.set_zp rs1, rs2` | Signed low 32 bits of each source | Retain `zin` and `zout` |
| `xrequant rd, rs1, rs2` | One signed input and a multiplier | Sign-extend the INT8 or INT32 result into `rd` |
| `xrequant.p2 rd, rs1, rs2` | Two signed INT32 inputs and one shared multiplier | Pack two INT8 results into the low 16 bits of `rd` |

### Instruction encoding

| Bits | 31–25 | 24–20 | 19–15 | 14–12 | 11–7 | 6–0 |
|---|---|---|---|---|---|---|
| Field | funct7 | rs2 | rs1 | funct3 | rd | opcode |
| Value | 0000000 | varies | varies | operation | varies | 1011011 |

| Instruction | funct3 | rs1 | rs2 | rd | Match | Mask |
|---|---|---|---|---|---|---|
| `xrequant.cfg` | 000 | CFG | x0 | x0 | `0x0000005B` | `0xFFF07FFF` |
| `xrequant.set_zp` | 001 | zin | zout | x0 | `0x0000105B` | `0xFE007FFF` |
| `xrequant` | 010 | Input | Multiplier | Result | `0x0000205B` | `0xFE00707F` |
| `xrequant.p2` | 011 | Input pair | Multiplier | Result pair | `0x0000305B` | `0xFE00707F` |

The [decoder](../src/hw/xrequant_reg/xrequant_reg_decode.sv) recognizes a word when `(word & mask) == match`. All four operations use custom-2 opcode `0x5B`. Values 4–7 of `funct3` are illegal in v1. A destination can overlap either source. Writing to `x0` discards the result while retaining the normal fault checks.

### Packing the 64-bit configuration register

| Bits | Field | Width | Description |
|---|---|---:|---|
| `[63:9]` | Reserved | 55 bits | Must be zero |
| `[8:3]` | Shift | 6 bits | 1–63 for modes 0–3, 0–31 for the second shift in mode 4 |
| `[2:0]` | Mode | 3 bits | 0–4 as defined above |

The wrapper packs `CFG = mode + (shift << 3)` after validating both fields. Reset clears both setup-valid flags. Initialize CFG and SET_ZP in either order before the first conversion, even when both zero points are zero. Each setter changes only its own fields. Conversion checks the zero points against the selected mode. The multiplier comes from `rs2` on each conversion.

### Scalar and packed register layout

Scalar mode uses all 64 bits of `rs1` in modes 0 and 1, the low 32 bits in modes 2 and 4, and the low 8 bits in mode 3. The selected field is signed. P2 is legal only in modes 2 and 4. Both lanes share the same mode, shift, zero points and multiplier. Use separate scalar instructions when adjacent elements need different multipliers.

| Field | P2 interpretation |
|---|---|
| `rs1[31:0]` | Signed INT32 input 0 |
| `rs1[63:32]` | Signed INT32 input 1 |
| `rs2[63:0]` | Shared signed multiplier |
| `rd[7:0]` | INT8 result 0 |
| `rd[15:8]` | INT8 result 1 |
| `rd[63:16]` | Zero |

### Full command example to run XRequant

The [full-inference test](../tests/sw/full/test_allblocks.c) converts `{-9, 300, 5}` using mode 2, multiplier 3, shift 2 and output zero point 1. The following example expands the helper call into setup, one P2 conversion and a scalar tail.

```c
#include "xrequant_reg.h"

void convert_three(const int32_t input[3], int8_t output[3])
{
    uint64_t cfg;
    if (!xreqr_pack_cfg(2, 2, &cfg)) {
        __builtin_trap();
    }
    xreqr_cfg(cfg);                 // 0x12
    xreqr_set_zp(0, 1);

    const uint64_t pair = (uint32_t)input[0] |
                          ((uint64_t)(uint32_t)input[1] << 32);
    const uint64_t result = xreqr_p2(pair, 3);
    output[0] = (int8_t)(uint8_t)result;
    output[1] = (int8_t)(uint8_t)(result >> 8);
    output[2] = (int8_t)xreqr_scalar((uint32_t)input[2], 3);
}
```

| Input | Product | Rounded after shift 2 | Add 1 | Stored INT8 |
|---:|---:|---:|---:|---:|
| −9 | −27 | −7 | −6 | −6 |
| 300 | 900 | 225 | 226 | 127 |
| 5 | 15 | 4 | 5 | 5 |

The first pair enters `rs1` as `0x0000012CFFFFFFF7`. P2 returns `0x0000000000007FFA`. The low byte `0xFA` represents −6 and the next byte `0x7F` represents 127. The scalar tail returns 5. The three stored values are `{-6, 127, 5}`.

### Sharing data with XTile

XRequant operates on CPU registers. When XTile produces the input, its [DMA cache maintenance](xtile.md#sharing-memory-with-cv-wally) must finish before the CPU loads the results. The CPU can then add bias, issue the conversions and store the output bytes through its normal memory path. XRequant itself requires no DMA setup or cache block instructions.

## 3. Hardware architecture

![Xreuqant Register Based Architecture](diagrams/xrequant_architecture.png)


The [CV-Wally core](../cvw_custom/modified/src/wally/wallypipelinedcore.sv) instantiates `xrequant_reg_execute` for RV64. The unit receives a 32-bit instruction and two forwarded 64-bit source operands in Execute (E). It returns a 64-bit result to the [integer datapath](../cvw_custom/modified/src/ieu/datapath.sv) and reports faults in Memory (M).


## 4. RTL Implementation

| SystemVerilog file | Function |
|---|---|
| [xrequant_reg_execute.sv](../src/hw/xrequant_reg/xrequant_reg_execute.sv) | Connects the unit to CV-Wally, forwards setup values and controls stalls, partial-product registers and faults. |
| [xrequant_reg_cfg.sv](../src/hw/xrequant_reg/xrequant_reg_cfg.sv) | Retains mode, shift, both zero points and the two setup-valid flags. |
| [xrequant_reg_front.sv](../src/hw/xrequant_reg/xrequant_reg_front.sv) | Combines instruction decoding, setup checks and operand preparation. |
| [xrequant_reg_decode.sv](../src/hw/xrequant_reg/xrequant_reg_decode.sv) | Recognizes the four encodings. One instance is in the IEU controller and one is in the XRequant front end. |
| [xrequant_reg_validate.sv](../src/hw/xrequant_reg/xrequant_reg_validate.sv) | Checks setup validity, mode, shift, multiplier, zero points and P2 eligibility. |
| [xrequant_reg_prepare.sv](../src/hw/xrequant_reg/xrequant_reg_prepare.sv) | Selects the signed input width and subtracts the input zero point in mode 3. |
| [xrequant_reg_mul_partials.sv](../src/hw/xrequant_reg/xrequant_reg_mul_partials.sv) | Multiplies one prepared operand by the low and high halves of the shared multiplier. |
| [xrequant_reg_mul_merge.sv](../src/hw/xrequant_reg/xrequant_reg_mul_merge.sv) | Shifts and adds the registered partial products to recover the signed 128-bit product. |
| [xrequant_reg_finish.sv](../src/hw/xrequant_reg/xrequant_reg_finish.sv) | Selects the rounding path, combines active lane errors and formats the 64-bit destination. |
| [xrequant_reg_round_first.sv](../src/hw/xrequant_reg/xrequant_reg_round_first.sv) | Checks the product and rounding addition for INT64 overflow, then applies the first rounded shift. |
| [xrequant_reg_round_second.sv](../src/hw/xrequant_reg/xrequant_reg_round_second.sv) | Implements the mode 4 second shift with ties away from zero. |
| [xrequant_reg_finalize.sv](../src/hw/xrequant_reg/xrequant_reg_finalize.sv) | Checks INT32 range or adds the output zero point and saturates to INT8. |

## 5. Spike and RTL behavior

Spike keeps the setup state per hart. Its [CFG](../spike_custom/modified/riscv/insns/xreqr_cfg.h) and [SET_ZP](../spike_custom/modified/riscv/insns/xreqr_set_zp.h) handlers update that state. The [scalar](../spike_custom/modified/riscv/insns/xreqr_scalar.h) and [P2](../spike_custom/modified/riscv/insns/xreqr_p2.h) handlers use the same [arithmetic checks](../spike_custom/modified/riscv/xreqr_common.h). CV-Wally routes the cause through its [trap logic](../cvw_custom/modified/src/privileged/trap.sv).

| Condition | Spike | CV-Wally |
|---|---|---|
| Invalid encoding, reserved CFG bits, invalid mode or shift | Illegal instruction, cause 2. Previous CFG remains valid if already set. | Decode or setup checks reject the instruction and prevent a setup write. |
| Missing CFG or ZP, incompatible zero points, illegal P2 mode or invalid mode 4 multiplier | Illegal instruction, cause 2. | The front end rejects the conversion with cause 2. |
| Product, rounding addition or output addition exceeds INT64, or a checked result exceeds INT32 | Project-specific arithmetic exception, cause 25. | The finish logic reports an arithmetic error and the execute unit raises cause 25. |
| INT8 result outside [−128, 127] after valid arithmetic | Return the nearest endpoint. | The finalizer saturates the result without a fault. |
| Either P2 lane fails | Leave `rd` unchanged. | Suppress writeback for the entire pair. |

A successful scalar or P2 conversion retires as one instruction. Spike can verify register values and instruction counts. Use CV-Wally to measure cycles. The bare-metal code assumes exclusive use of the retained setup. A handler that changes it must restore the interrupted code’s settings before execution resumes.
