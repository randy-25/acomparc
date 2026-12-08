# All currently connected CPU setup operations; no xtile.run or DMA.
    .option norvc
    .option norelax
    .section .text.init,"ax",@progbits
    .balign 4
    .globl _start
_start:
    la      t0, xtile_setup_trap
    csrw    mtvec, t0

    # 1. Explicit zero points must set the written flag, even for x0 operands.
    .insn r 0x0b, 3, 0, x0, x0, x0

    # 2. Basic AB, C, CFG and signed zero-point commands.
    addi    t0, zero, 256
    addi    t1, zero, 512
    .insn r 0x0b, 1, 0, x0, t0, t1
    addi    t0, zero, 768
    .insn r 0x0b, 2, 0, x0, t0, x0
    # types=INT8/INT8; tile=8x8; M=12, N=10, K=20.
    li      t0, ((20 << 28) | (10 << 18) | (12 << 8) | (7 << 5) | (7 << 2))
    .insn r 0x0b, 0, 0, x0, t0, x0
    addi    t0, zero, -5
    addi    t1, zero, 7
    .insn r 0x0b, 3, 0, x0, t0, t1

    # 3. Five consecutive setup instructions; AB is repeated on purpose.
    li      s0, 0x80001000
    li      s1, 0x80002000
    li      s2, 0x80003000
    # A=INT32, B=INT8; requested tile=4x4; M=8, N=8, K=16.
    li      s3, ((16 << 28) | (8 << 18) | (8 << 8) | (3 << 5) | (3 << 2) | 1)
    li      s4, -128
    li      s5, 127
    .balign 32
    .globl xtile_back_to_back
xtile_back_to_back:
    .insn r 0x0b, 1, 0, x0, s0, s1
    .insn r 0x0b, 1, 0, x0, s0, s1
    .insn r 0x0b, 2, 0, x0, s2, x0
    .insn r 0x0b, 0, 0, x0, s3, x0
    .insn r 0x0b, 3, 0, x0, s4, s5

    # 4. set_zp takes signed low 32 bits and ignores upper 32 bits.
    li      t0, 0x00000001fffffffb
    li      t1, 0xffffffff00000007
    .insn r 0x0b, 3, 0, x0, t0, t1

    # 5. Retain the upper bits of the RV64 base registers.
    # These examples also fit within 56 physical-address bits.
    li      t0, 0x0012345680001000
    li      t1, 0x00abcdef80002000
    .insn r 0x0b, 1, 0, x0, t0, t1
    li      t0, 0x00fedcba80003000
    .insn r 0x0b, 2, 0, x0, t0, x0

    # 6. Real load-to-setup dependencies (including immediate load-use).
    la      t2, xtile_load_values
    ld      t0, 0(t2)
    ld      t1, 8(t2)
    .insn r 0x0b, 1, 0, x0, t0, t1
    ld      t0, 16(t2)
    .insn r 0x0b, 2, 0, x0, t0, x0

    # 7. Exercise all ten dimension bits and the high portion of CFG.
    # Both types INT32; tile=8x8; M=N=1023, K=512.
    li      t0, ((512 << 28) | (1023 << 18) | (1023 << 8) | 255)
    .insn r 0x0b, 0, 0, x0, t0, x0

    # 8. Train one conditional branch as not-taken, then take it.
    # The first 15 iterations execute set_c. Iteration 16 must skip it.
    li      t0, 0x700
    li      t3, 0
    li      t4, 16
    .balign 32
xtile_branch_training:
    addi    t3, t3, 1
    beq     t3, t4, xtile_branch_training_done
    .globl xtile_guarded_set_c
xtile_guarded_set_c:
    .insn r 0x0b, 2, 0, x0, t0, x0
    jal     zero, xtile_branch_training
xtile_branch_training_done:

    # 9. Taken branches skip each kind of setup instruction.
    # None of these four commands may produce a write enable.
    li      t0, 0x555
    li      t1, 0x666
    beq     zero, zero, xtile_skip_cfg
    .insn r 0x0b, 0, 0, x0, t0, x0
xtile_skip_cfg:
    beq     zero, zero, xtile_skip_ab
    .insn r 0x0b, 1, 0, x0, t0, t1
xtile_skip_ab:
    beq     zero, zero, xtile_skip_c
    .insn r 0x0b, 2, 0, x0, t0, x0
xtile_skip_c:
    beq     zero, zero, xtile_skip_zp
    .insn r 0x0b, 3, 0, x0, t0, t1
xtile_skip_zp:

    # 10. Zero pointer values are explicit setup writes; no memory access occurs.
    .insn r 0x0b, 1, 0, x0, x0, x0
    .insn r 0x0b, 2, 0, x0, x0, x0
    .insn r 0x0b, 3, 0, x0, x0, x0

    # 11. Final updates demonstrate that execution continued after the branches.
    li      t0, 0x8000a000
    li      t1, 0x8000b000
    .insn r 0x0b, 1, 0, x0, t0, t1
    li      t0, 0x8000c000
    .insn r 0x0b, 2, 0, x0, t0, x0
    .globl xtile_setup_done
xtile_setup_done:
    jal     zero, xtile_setup_done

    .balign 4
    .globl xtile_setup_trap
xtile_setup_trap:
    csrr    a0, mcause
    csrr    a1, mepc
    csrr    a2, mtval
    .globl xtile_setup_trap_stop
xtile_setup_trap_stop:
    jal     zero, xtile_setup_trap_stop

    .section .data,"aw",@progbits
    .balign 8
xtile_load_values:
    .dword 0x80005000
    .dword 0x80006000
    .dword 0x80007000

    .section .tohost,"aw",@progbits
    .balign 64
    .globl tohost
tohost:
    .dword 0
    .balign 64
    .globl fromhost
fromhost:
    .dword 0
