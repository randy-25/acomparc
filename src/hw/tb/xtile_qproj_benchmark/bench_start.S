# Same wrapper/data layout in both executables. BENCH_XTILE selects the engine.
    .option norvc
    .option norelax
    .section .text.init,"ax",@progbits
    .balign 4
    .globl _start
_start:
    la      sp, bench_stack_top
    la      gp, __global_pointer$
    la      t0, bench_trap
    csrw    mtvec, t0
    li      s11, 0

    # Empty back-to-back timer pair: reported, not silently subtracted.
    .balign 64
    csrr    s4, mcycle
    csrr    s5, mcycle
    sub     s6, s5, s4

    # Common pointer preparation is outside both timed regions.
    la      a0, xtile_a
    la      a1, xtile_bt
    la      a2, xtile_c
    li      a3, ((128 << 28) | (128 << 18) | (32 << 8) | (7 << 5) | (7 << 2))

    .balign 64
    .globl bench_total_start
bench_total_start:
    csrr    s8, mcycle
#ifdef BENCH_XTILE
    .insn r 0x0b, 0, 0, x0, a3, x0
    .insn r 0x0b, 1, 0, x0, a0, a1
    .insn r 0x0b, 2, 0, x0, a2, x0
    .insn r 0x0b, 3, 0, x0, x0, x0
#endif
    .globl bench_kernel_start
bench_kernel_start:
    csrr    s9, mcycle
    .globl bench_kernel_instruction
bench_kernel_instruction:
#ifdef BENCH_XTILE
    .insn r 0x0b, 4, 0, x0, x0, x0
#else
    jal     ra, scalar_matmul_qproj
#endif
    .globl bench_kernel_end
bench_kernel_end:
    csrr    s10, mcycle
#ifdef BENCH_XTILE
    # DONE already includes completed DMA stores to RAM.
    mv      s7, s10
#else
    # In this Wally implementation fence.i flushes D$ and invalidates I$.
    # Measure this extra cost separately from the CPU-visible kernel endpoint.
    fence.i
    csrr    s7, mcycle
#endif

    # Send a timing packet through ordinary CPU register writeback.
    # C is compiled with s11 reserved so it cannot create marker writes.
    li      s11, 2
    mv      t0, s8               # total start
    mv      t1, s9               # kernel/run start
    mv      t2, s10              # kernel/run end
    mv      t3, s7               # RAM-complete end
    mv      t4, s6               # empty timer-pair cost
    li      s11, 3

    # Verify all outputs outside the timed regions.
    la      t2, xtile_c
    la      t3, xtile_expected_c
    li      t4, 4096
bench_verify_loop:
    lw      t0, 0(t2)
    lw      t1, 0(t3)
    bne     t0, t1, bench_fail
    addi    t2, t2, 4
    addi    t3, t3, 4
    addi    t4, t4, -1
    bne     t4, zero, bench_verify_loop
    li      s11, 1
    nop
    nop
bench_done:
    jal     zero, bench_done

bench_fail:
    li      s11, -1
    nop
    nop
bench_fail_done:
    jal     zero, bench_fail_done

    .balign 4
bench_trap:
    csrr    a0, mcause
    csrr    a1, mepc
    csrr    a2, mtval
    li      s11, -2
    nop
    nop
bench_trap_done:
    jal     zero, bench_trap_done
