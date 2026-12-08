# First CPU-driven run: A=[3], BT=[-4], INT8 x INT8 -> INT32 C=[-12].
# Input data and the C sentinel are initialized by the ELF loader, not by CPU
# stores. C occupies its own untouched 64-byte line before the run.
    .option norvc
    .option norelax
    .section .text.init,"ax",@progbits
    .balign 4
    .globl _start
_start:
    la      t0, xtile_run_trap
    csrw    mtvec, t0
    li      s11, 0

    # A/B types=INT8, requested rows=columns=1 (encoded zero), M=N=K=1.
    li      t0, ((1 << 28) | (1 << 18) | (1 << 8))
    .insn r 0x0b, 0, 0, x0, t0, x0
    la      t0, xtile_a
    la      t1, xtile_bt
    .insn r 0x0b, 1, 0, x0, t0, t1
    la      t0, xtile_c
    .insn r 0x0b, 2, 0, x0, t0, x0
    .insn r 0x0b, 3, 0, x0, x0, x0

    # Keep the run and its immediate successor instructions in one cache line.
    .balign 64
    .globl xtile_run_instruction
xtile_run_instruction:
    .insn r 0x0b, 4, 0, x0, x0, x0
    .globl xtile_run_after
xtile_run_after:
    la      t2, xtile_c
    lw      t0, 0(t2)
    li      t1, -12
    bne     t0, t1, xtile_run_fail
    li      s11, 1                 # CPU pass marker, observed at writeback.
    nop
    nop
    .globl xtile_run_done
xtile_run_done:
    jal     zero, xtile_run_done

xtile_run_fail:
    li      s11, -1                # CPU compared C and found a mismatch.
    nop
    nop
    .globl xtile_fail_done
xtile_fail_done:
    jal     zero, xtile_fail_done

    .balign 4
    .globl xtile_run_trap
xtile_run_trap:
    csrr    a0, mcause
    csrr    a1, mepc
    csrr    a2, mtval
    li      s11, -2                # Unexpected synchronous trap.
    nop
    nop
    .globl xtile_trap_done
xtile_trap_done:
    jal     zero, xtile_trap_done

    .section .data,"aw",@progbits
    .balign 64
    .globl xtile_a
xtile_a:
    .byte   3
    .balign 64
    .globl xtile_bt
xtile_bt:
    .byte   -4
    .balign 64
    .globl xtile_c
xtile_c:
    .word   0x13579bdf
    .zero   60

    .section .tohost,"aw",@progbits
    .balign 64
    .globl tohost
tohost:
    .dword  0
    .balign 64
    .globl fromhost
fromhost:
    .dword  0
