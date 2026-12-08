// Directed architectural checks for mixed XTILE/XREQUANT pipeline control.
.option norvc
.option norelax

.macro XCFG rs
    .insn r 0x5b, 0, 0, x0, \rs, x0
.endm
.macro XZP rs1, rs2
    .insn r 0x5b, 1, 0, x0, \rs1, \rs2
.endm
.macro XSCALAR rd, rs1, rs2
    .insn r 0x5b, 2, 0, \rd, \rs1, \rs2
.endm
.macro XP2 rd, rs1, rs2
    .insn r 0x5b, 3, 0, \rd, \rs1, \rs2
.endm
.macro CASE number, label
\label:
    li s4, \number
    la s0, \label
.endm
.macro CHECK actual, expected
    mv t3, \actual
    li t2, \expected
    bne t2, t3, fail
.endm
.macro BASELINE
    li a0, 26              // mode2, shift3
    XCFG a0
    li a1, -5
    XZP x0, a1
    li a0, 20
    li a1, 3
.endm
.macro EXPECT_ECALL pc, resume
    la s5, \pc
    li s6, 11
    li s7, 0
    la s9, \resume
.endm

.section .text.init,"ax",@progbits
.globl _start
_start:
    la sp, stack_top
    la t0, trap_handler
    csrw mtvec, t0
    csrw mie, zero
    csrci mstatus, 8
    li s4, 0
    la s0, _start
    li s6, 0               // no trap expected except at explicit ECALL sites
    li s8, 0               // total trap count
    BASELINE

    CASE 1, mixed_xtile_cfg
    li t0, ((1 << 28) | (1 << 18) | (1 << 8))
    .balign 64
    .insn r 0x0b, 0, 0, x0, t0, x0
    XSCALAR a2, a0, a1
    CHECK a2, 3

    CASE 2, mixed_xtile_ab
    la t0, xtile_a
    la t1, xtile_bt
    .balign 64
    .insn r 0x0b, 1, 0, x0, t0, t1
    XSCALAR a2, a0, a1
    CHECK a2, 3

    CASE 3, mixed_xtile_c
    la t0, xtile_c
    .balign 64
    .insn r 0x0b, 2, 0, x0, t0, x0
    XSCALAR a2, a0, a1
    CHECK a2, 3

    CASE 4, mixed_xtile_zp
    li t0, 2
    li t1, -1
    .balign 64
    .insn r 0x0b, 3, 0, x0, t0, t1
    XSCALAR a2, a0, a1
    CHECK a2, 3

    CASE 5, mixed_xtile_run
    .balign 64
    .insn r 0x0b, 4, 0, x0, x0, x0
    XSCALAR a2, a0, a1
    CHECK a2, 3

    CASE 6, mixed_xtile_result
    // No CPU access to C's cache line occurs before XTILE completes.
    la t0, xtile_c
    lw t1, 0(t0)
    CHECK t1, -15          // (7 - 2) * (-4 - (-1))

    CASE 7, branch_skips_cfg
    li t4, 8
cfg_loop:
    BASELINE
    li t0, 10              // mode2, shift1: would change result 3 -> 25
    addi t4, t4, -1
    .balign 64
    beqz t4, cfg_taken
    XCFG t0
    j cfg_loop
cfg_taken:
    XSCALAR a2, a0, a1
    CHECK a2, 3

    CASE 8, branch_skips_zp
    li t4, 8
zp_loop:
    BASELINE
    li t0, 99              // would change output zero point
    addi t4, t4, -1
    .balign 64
    beqz t4, zp_taken
    XZP x0, t0
    j zp_loop
zp_taken:
    XSCALAR a2, a0, a1
    CHECK a2, 3

    CASE 9, branch_skips_scalar_fault
    li t0, 10              // mode2, shift1
    XCFG t0
    XZP x0, x0
    li t4, 8
scalar_loop:
    li a1, (1 << 62)
    li a2, 0x8877665544332211
    addi t4, t4, -1
    seqz t0, t4
    slli a0, t0, 1         // zero during training; 2 on final taken iteration
    .balign 64
    beqz t4, scalar_taken
    XSCALAR a2, a0, a1
    j scalar_loop
scalar_taken:
    CHECK a2, 0x8877665544332211
    CHECK s8, 0

    CASE 10, branch_skips_p2_fault
    li t4, 8
p2_loop:
    li a1, (1 << 62)
    li a2, 0x8877665544332211
    addi t4, t4, -1
    seqz t0, t4
    slli a0, t0, 33
    add a0, a0, t0         // final raw lanes = {2,1}; lane1 would overflow
    .balign 64
    beqz t4, p2_taken
    XP2 a2, a0, a1
    j p2_loop
p2_taken:
    CHECK a2, 0x8877665544332211
    CHECK s8, 0

    // Place ECALL immediately before a younger custom instruction. The
    // handler skips both slots, so only the older ECALL retires as a trap.
    // These check architectural cancellation; actual stage overlap depends
    // on pipeline/cache timing and is not inferred from a functional pass.
    CASE 11, ecall_cancels_cfg
    BASELINE
    li t0, 10
    EXPECT_ECALL ecall_cfg, after_ecall_cfg
    .balign 64
ecall_cfg:
    ecall
    XCFG t0
after_ecall_cfg:
    li s6, 0
    XSCALAR a2, a0, a1
    CHECK a2, 3
    CHECK s8, 1

    CASE 12, ecall_cancels_zp
    li t0, 99
    EXPECT_ECALL ecall_zp, after_ecall_zp
    .balign 64
ecall_zp:
    ecall
    XZP x0, t0
after_ecall_zp:
    li s6, 0
    XSCALAR a2, a0, a1
    CHECK a2, 3
    CHECK s8, 2

    CASE 13, ecall_cancels_scalar
    li a2, 0x8877665544332211
    EXPECT_ECALL ecall_scalar, after_ecall_scalar
    .balign 64
ecall_scalar:
    ecall
    XSCALAR a2, a0, a1
after_ecall_scalar:
    li s6, 0
    CHECK a2, 0x8877665544332211
    CHECK s8, 3

    CASE 14, ecall_cancels_p2
    li a0, 0x0000002800000014
    li a2, 0x8877665544332211
    EXPECT_ECALL ecall_p2, after_ecall_p2
    .balign 64
ecall_p2:
    ecall
    XP2 a2, a0, a1
after_ecall_p2:
    li s6, 0
    CHECK a2, 0x8877665544332211
    CHECK s8, 4

    CASE 15, recovery_mode4_p2
    li t0, 12              // mode4, shift1
    XCFG t0
    XZP x0, x0
    li a0, 0xfffffffe00000001
    li a1, (1 << 30)
    XP2 a2, a0, a1
    CHECK a2, 0xff01
    CHECK s8, 4

    la t0, selfcheck_record
    li t1, 1
    sd t1, 0(t0)
    sd s4, 8(t0)
    fence rw, rw
    la t0, tohost
    sw t1, 0(t0)
finished:
    j finished

fail:
    la t0, selfcheck_record
    li t1, 2
    sd t1, 0(t0)
    sd s4, 8(t0)
    sd s0, 16(t0)
    sd t2, 24(t0)
    sd t3, 32(t0)
    fence rw, rw
    slli t1, s4, 1
    ori t1, t1, 1
    la t0, tohost
    sw t1, 0(t0)
    j finished

.balign 4
trap_handler:
    csrr t3, mcause
    mv t2, s6
    beqz s6, fail          // unexpected trap in an ordinary test case
    bne t2, t3, fail
    csrr t3, mepc
    mv t2, s5
    bne t2, t3, fail
    csrr t3, mtval
    mv t2, s7
    bne t2, t3, fail
    addi s8, s8, 1
    csrw mepc, s9
    mret

.section .data,"aw",@progbits
.balign 64
xtile_a:
    .byte 7
    .zero 63
xtile_bt:
    .byte -4
    .zero 63
xtile_c:
    .word 0x13579bdf
    .zero 60
// All Wally marker symbols have distinct addresses, including data neighbours.
.globl begin_signature, selfcheck_record, sig_end_canary
begin_signature:
    .dword 0
selfcheck_record:
    .dword 0, 0, 0, 0, 0
sig_end_canary:
    .dword 0
    .dword 0

.section .tohost,"aw",@progbits
.balign 64
.globl tohost, fromhost
tohost: .dword 0
fromhost: .dword 0

.section .bss
.balign 16
    .space 1024
stack_top:
