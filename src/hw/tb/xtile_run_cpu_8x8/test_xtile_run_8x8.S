# Full 8x8 output tile, K=8, signed INT8 inputs and INT32 outputs.
# Data comes from the ELF loader; CPU does not touch C before RUN.
    .option norvc
    .option norelax
    .section .text.init,"ax",@progbits
    .balign 4
    .globl _start
_start:
    la      t0, xtile_run_trap
    csrw    mtvec, t0
    li      s11, 0
    # Types=INT8/INT8, tile=8x8 (encoded 7/7), M=N=K=8.
    li      t0, ((8 << 28) | (8 << 18) | (8 << 8) | (7 << 5) | (7 << 2))
    .insn r 0x0b, 0, 0, x0, t0, x0
    la      t0, xtile_a
    la      t1, xtile_bt
    .insn r 0x0b, 1, 0, x0, t0, t1
    la      t0, xtile_c
    .insn r 0x0b, 2, 0, x0, t0, x0
    .insn r 0x0b, 3, 0, x0, x0, x0

    .balign 64
    .globl xtile_run_instruction
xtile_run_instruction:
    .insn r 0x0b, 4, 0, x0, x0, x0
    .globl xtile_run_after
xtile_run_after:
    la      t2, xtile_c
    la      t3, xtile_expected_c
    li      t4, 64
xtile_verify_loop:
    lw      t0, 0(t2)
    lw      t1, 0(t3)
    bne     t0, t1, xtile_run_fail
    addi    t2, t2, 4
    addi    t3, t3, 4
    addi    t4, t4, -1
    bne     t4, zero, xtile_verify_loop
    li      s11, 1
    nop
    nop
    .globl xtile_run_done
xtile_run_done:
    jal     zero, xtile_run_done

xtile_run_fail:
    li      s11, -1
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
    li      s11, -2
    nop
    nop
    .globl xtile_trap_done
xtile_trap_done:
    jal     zero, xtile_trap_done

    .section .data,"aw",@progbits
    .balign 64
    .globl xtile_a
xtile_a:
    .byte -6, -1, 4, -4, 1, 6, -2, 3
    .byte -3, 2, -6, -1, 4, -4, 1, 6
    .byte 0, 5, -3, 2, -6, -1, 4, -4
    .byte 3, -5, 0, 5, -3, 2, -6, -1
    .byte 6, -2, 3, -5, 0, 5, -3, 2
    .byte -4, 1, 6, -2, 3, -5, 0, 5
    .byte -1, 4, -4, 1, 6, -2, 3, -5
    .byte 2, -6, -1, 4, -4, 1, 6, -2
    .balign 64
    .globl xtile_bt
xtile_bt:
    .byte -5, -3, -1, 1, 3, 5, -4, -2
    .byte 2, 4, -5, -3, -1, 1, 3, 5
    .byte -2, 0, 2, 4, -5, -3, -1, 1
    .byte 5, -4, -2, 0, 2, 4, -5, -3
    .byte 1, 3, 5, -4, -2, 0, 2, 4
    .byte -3, -1, 1, 3, 5, -4, -2, 0
    .byte 4, -5, -3, -1, 1, 3, 5, -4
    .byte 0, 2, 4, -5, -3, -1, 1, 3
    .balign 64
    .globl xtile_c
xtile_c:
    .word 0x13579bdf, 0x13579bdf, 0x13579bdf, 0x13579bdf, 0x13579bdf, 0x13579bdf, 0x13579bdf, 0x13579bdf
    .word 0x13579bdf, 0x13579bdf, 0x13579bdf, 0x13579bdf, 0x13579bdf, 0x13579bdf, 0x13579bdf, 0x13579bdf
    .word 0x13579bdf, 0x13579bdf, 0x13579bdf, 0x13579bdf, 0x13579bdf, 0x13579bdf, 0x13579bdf, 0x13579bdf
    .word 0x13579bdf, 0x13579bdf, 0x13579bdf, 0x13579bdf, 0x13579bdf, 0x13579bdf, 0x13579bdf, 0x13579bdf
    .word 0x13579bdf, 0x13579bdf, 0x13579bdf, 0x13579bdf, 0x13579bdf, 0x13579bdf, 0x13579bdf, 0x13579bdf
    .word 0x13579bdf, 0x13579bdf, 0x13579bdf, 0x13579bdf, 0x13579bdf, 0x13579bdf, 0x13579bdf, 0x13579bdf
    .word 0x13579bdf, 0x13579bdf, 0x13579bdf, 0x13579bdf, 0x13579bdf, 0x13579bdf, 0x13579bdf, 0x13579bdf
    .word 0x13579bdf, 0x13579bdf, 0x13579bdf, 0x13579bdf, 0x13579bdf, 0x13579bdf, 0x13579bdf, 0x13579bdf
    .balign 64
    .globl xtile_expected_c
xtile_expected_c:
    .word 60, -10, -14, -7, 33, -4, -30, 32
    .word -10, 60, -13, -42, -5, 32, -30, -4
    .word -41, 26, 27, -38, -4, -36, 9, -1
    .word 32, -47, 28, 70, -42, 0, 9, -37
    .word 1, 10, -36, 61, 37, -42, 22, 31
    .word -17, -11, 17, -65, 51, 46, -69, 47
    .word 4, 7, -34, -9, -39, 30, 22, -41
    .word -14, -14, 19, 8, -25, -25, 74, -25

    .section .tohost,"aw",@progbits
    .balign 64
    .globl tohost
tohost:
    .dword 0
    .balign 64
    .globl fromhost
fromhost:
    .dword 0
