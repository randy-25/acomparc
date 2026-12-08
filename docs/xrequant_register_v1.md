# Register-based XREQUANT v1

Status: instruction specification and tested host semantic model. CFG/ZP RTL
and a testbench are supplied but have not been simulated here. The arithmetic
RTL, Spike integration, and CV-Wally integration are not implemented by this
package. No cycle, area, or timing result is claimed.

This design is separate from the previous buffer-wide XREQUANT engine. It has
no DMA, RUN, element count, retained multiplier, or retained memory pointers.
The first implementation milestone comprises CFG, SET_ZP, scalar conversion,
and packed conversion. The fused-load form is reserved for a later milestone.

## 1. Instruction interface

| Mnemonic | Sources | Effect |
|---|---|---|
| `xrequant.cfg rs1` | Packed configuration | Retain mode and shift |
| `xrequant.set_zp rs1, rs2` | Low signed INT32 of each register | Retain input/output zero points |
| `xrequant rd, rs1, rs2` | Input value and signed INT64 multiplier | Return one sign-extended conversion result |
| `xrequant.p2 rd, rs1, rs2` | Two packed INT32 inputs and shared multiplier | Return two packed INT8 results |
| `xrequant.ld rd, rs1, rs2` | Address and multiplier | Future fused load and conversion; illegal in v1 |

Names are explanatory mnemonics. The C wrappers emit `.insn`; assembler
mnemonic registration is not provided. RV64 is required.

## 2. Retained configuration

| CFG bits | Meaning |
|---|---|
| `[2:0]` | Mode |
| `[8:3]` | Shift |
| `[63:9]` | Reserved, must be zero |

Modes 0–3 allow shift 1–63; mode 4 allows shift 0–31. Modes 5–7 are illegal.
An invalid CFG traps and preserves the previous configuration and valid flag.
SET_ZP always captures the low 32 bits as signed; upper bits are ignored.
Mode-specific ZP compatibility is checked when a conversion executes, allowing
the setters in either order. Each setter updates only its own category.

Reset marks CFG and ZP invalid and clears their values. Both categories must be
explicitly initialized before conversion, including zero ZPs. Values survive
successful conversions and arithmetic faults. Changing CFG does not clear ZP.
There is no count or multiplier setup-valid flag in this design.

Configuration is per hart. Setters change state only on architectural commit;
flushed or faulting instructions must not update it. CPU integration must handle
dependencies between setters and conversions. In the initial bare-metal scope,
software interrupt/trap handlers must preserve the configuration if they use
XREQUANT. Context save/restore instructions are not part of v1; privileged and
multitasking lifecycle support remains future work.

## 3. Scalar arithmetic

Let x be the signed input, m = signed INT64(rs2), s the configured shift,
zin/zout the retained signed INT32 zero points. For narrower inputs, interpret
only the corresponding low bits of rs1; ignore its upper bits.

| Mode | Input | Equation | Output | Constraints |
|---|---|---|---|---|
| 0 | INT64 | `Rplus(x,s)` | Checked INT32 | zin=zout=0; multiplier ignored |
| 1 | INT64 | `clamp8(Rplus(x*m,s)+zout)` | INT8 | zin=0 |
| 2 | INT32 | `clamp8(Rplus(x*m,s)+zout)` | INT8 | zin=0 |
| 3 | INT8 | `Rplus((x-zin)*m,s)` | Checked INT32 | zout=0 |
| 4 | INT32 | `clamp8(Raway(Rplus(x*m,31),s)+zout)` | INT8 | zin=0; 1 <= m <= INT32_MAX |

The scalar INT8 or INT32 result is sign-extended into the entire 64-bit rd.
This register representation differs from the old unit's zero-filled INT8
32-bit output container; the represented integer is unchanged.

### Rounding

`Rplus(v,s) = floor((v + 2^(s-1)) / 2^s)`.
This is nearest rounding with exact ties toward positive infinity, e.g. 3/2
becomes 2 and -3/2 becomes -1. The addition is checked for signed INT64 overflow
BEFORE division/right shift.

For s>0, `Raway(v,s) = sign(v)*floor((abs(v)+2^(s-1))/2^s)`.
For s=0, `Raway(v,0)=v`. This rounds exact ties away from zero.
Mode 4 always performs its first shift of 31 and then the configured second
shift. Software issues the conversion instruction ONCE, including for P2.

Example distinguishing mode 4 from a combined shift: x=1, m=2^30, s=1,
zout=0 gives first-round result 1, second-round result 1. A single combined
shift by 32 with one rounding would give 0 and is incorrect for this mode.

### Width and overflow

All products must fit signed INT64 before rounding, even if the final output
would fit. The multiplier is signed INT64 in modes 1–3. Input centering in
mode 3 must be wide enough for signed INT8 minus arbitrary signed INT32
(33 signed bits suffice). Exact signed INT64 x INT64 multiplication may require
128 bits for calculation/overflow detection; this does not prescribe a
single-cycle 128-bit datapath.

Each Rplus offset addition and applicable output-ZP addition must fit INT64.
Modes 0/3 require the final value to fit INT32; there is no INT32 saturation.
`clamp8(v)=min(127,max(-128,v))`; INT8 saturation is successful conversion,
not an error. Mode 4's second-round range fits INT64 under its valid operands.

## 4. Packed semantics

P2 is legal ONLY for modes 2 and 4. Both lanes use the same multiplier, mode,
shift and ZPs. Per-channel parameters differing between the two values need
separate scalar operations or another future instruction.

| Field | Meaning |
|---|---|
| rs1[31:0] | Signed INT32 input 0 |
| rs1[63:32] | Signed INT32 input 1 |
| rs2[63:0] | Shared signed INT64 multiplier |
| rd[7:0] | INT8 output 0, raw two's-complement byte |
| rd[15:8] | INT8 output 1, raw two's-complement byte |
| rd[63:16] | Zero |

Both lanes must complete successfully before writing any rd bits. If either
fails, rd remains unchanged. Both rounding stages for mode 4 occur internally
for EACH lane. P2 means two elements, not two stages. It need not execute in
one cycle or require two physical arithmetic lanes.

For little-endian data, aligned `ld; xrequant.p2; sh` processes two adjacent
INT32 inputs and stores two adjacent INT8 outputs. If input alignment is only
four bytes, peel one scalar element when appropriate or pack two ordinary
32-bit loads explicitly. Use the scalar form for an odd final element. Input
and output buffers should not overlap in the supplied software loop.

## 5. Register overlap and traps

Read sources before destination modification. All rd/rs1/rs2 overlaps are legal.
x0 supplies zero and discards writes. rd=x0 does not suppress validation or
arithmetic faults. A failed conversion leaves all registers and retained setup
unchanged. Each successful conversion is one retired instruction, irrespective
of implementation cycles or number of lanes.

| Condition | Cause | mtval |
|---|---:|---|
| Invalid encoding/CFG, missing setup, invalid mode/ZP/multiplier | 2 | Faulting instruction word |
| Product/rounding overflow or required INT32 range failure | 25 | Faulting instruction word |

Cause 25 reuses the previous project's XREQUANT overflow convention; it is a
project-specific choice, not a standard RISC-V exception assignment. mepc points
to the faulting instruction. Instruction-fetch exceptions are CPU behavior.
Register-only v1 conversions cause no operand-memory faults.

## 6. Proposed nonconflicting encoding

Use custom-2 opcode `0x5b` and funct7=0 for every instruction. The old buffer
engine uses custom-1 (`0x2b`), and XTILE uses custom-0 (`0x0b`). This allocation
avoids those known collisions; integrating another extension requires checking
its opcode map. All instructions are 32 bits.

| Operation | funct3 | Fixed fields | MATCH | MASK |
|---|---:|---|---|---|
| CFG | 0 | rd=x0, rs2=x0 | 0x0000005b | 0xfff07fff |
| SET_ZP | 1 | rd=x0 | 0x0000105b | 0xfe007fff |
| Scalar | 2 | none | 0x0000205b | 0xfe00707f |
| P2 | 3 | none | 0x0000305b | 0xfe00707f |
| LD (future reservation) | 4 | none | 0x0000405b | 0xfe00707f |

Recognition is `(word & MASK)==MATCH`. LD and funct3=5–7 are illegal in v1.
Simulator extension enablement and decoder wiring require integration work.

## 7. Section 7 exploration and evaluation

| Milestone | Feature | Comparison |
|---|---|---|
| R0 | Existing scalar software arithmetic | Reference outputs and baseline |
| R1 | Scalar register XREQUANT | R0 vs R1 |
| R2 | Packed P2 | R1 vs R2 |
| R3, optional | Fused load + requantization | Compare identical packing/loop schedules to isolate fusion |

P2 is an additional compute proposal permitted by Section 7. Fused load plus
requantization adapts the load+MAC example, so no grading credit is guaranteed.
Other possible later experiments are CPU post-increment load/store, hardware
loops, limited dual issue, prefetching, and cache-configuration exploration.
None is claimed implemented by v1. A pipelined arithmetic block is not a
pipelined cache. An internal controller loop is not a CPU hardware loop.

For future LD, first validate configuration/parameters, load one signed input
through the CPU LSU/cache under normal access permissions, then convert and
commit rd. Resolve load/alignment faults before arithmetic, with rd unchanged
on either fault. The optional form is not a DMA engine and does not increment
the address or store a result. Detailed LSU/pipeline behavior must be specified
and tested before enabling this reserved encoding.

Measure instructions/output, cycles/output, code size, clock frequency,
hardware resources and total kernel time including loads/stores. Include setup
for short buffers; also report steady-state separately. Use matching cache and
memory-completion conditions. Spike supplies functional/instruction results,
not CV-Wally cycle timing. P2's two elements/instruction is not a measured
two elements/cycle claim. Check actual workload parameter sharing before
assuming the packed form can accelerate every conversion boundary.

## 8. Implementation order

1. Verify semantics and encoding with the supplied host model.
2. Add per-hart CFG/ZP state and four instruction handlers to the real Spike
   checkout; run bare-metal directed and differential tests.
3. Simulate CFG/ZP RTL, implement the arithmetic unit, and verify scalar/P2
   behavior, backpressure, flush/reset and exception commit.
4. Connect CV-Wally decode, register operands, forwarding/stalls and writeback.
5. Measure R1/R2 and decide whether the optional LD form is justified.

The host model is an integration reference, not a replacement Spike or CPU.
