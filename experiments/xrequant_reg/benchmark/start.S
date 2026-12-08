.option norvc
.option norelax
.section .text.init,"ax",@progbits
.globl _start
_start:
    la sp, stack_top
    la t0, unexpected_trap
    csrw mtvec, t0
    csrw mie, zero
    csrci mstatus, 8
    // Explicitly enable the two counters on both implementations.
    li t0, 5
    csrc mcountinhibit, t0
    call bench_main
    j emit_results

.balign 4
unexpected_trap:
    la t0, selfcheck_record
    li t1, 2
    sd t1, 0(t0)
    li t1, 0x7fff
    sd t1, 8(t0)
    csrr t1, mepc
    sd t1, 16(t0)
    sd zero, 24(t0)
    csrr t1, mcause
    sd t1, 32(t0)

emit_results:
    // Existing XTILE compact monitor keeps writebacks after the s11=2 marker.
    // These markers and packet emission occur after all timed/verified work.
    li s11, 2
    li s11, 0x58514201
    la t0, begin_signature
    la t2, end_signature
emit_loop:
    ld t1, 0(t0)           // Only x6 writes inside the frame carry payload.
    addi t0, t0, 8
    bltu t0, t2, emit_loop
    li s11, 0x58514202
    fence rw, rw
    la t0, selfcheck_record
    ld t1, 0(t0)
    li t2, 1
    beq t1, t2, signal_done
    li t2, 3
signal_done:
    la t0, tohost
    sw t2, 0(t0)
finished:
    j finished

.section .text,"ax",@progbits
.balign 64
.globl bench_measure
// a0=function, a1=input, a2=output, a3=N, a4=params, a5=Timing*.
// Stack/argument preparation and storing measurements are outside the interval.
bench_measure:
    addi sp, sp, -48
    sd ra, 0(sp)
    sd s0, 8(sp)
    sd s1, 16(sp)
    sd s2, 24(sp)
    sd s3, 32(sp)
    sd s4, 40(sp)
    mv t0, a0
    mv a0, a1
    mv a1, a2
    mv a2, a3
    mv a3, a4
    mv s4, a5
    .balign 64
    csrr s0, mcycle
    csrr s1, minstret
    jalr ra, t0, 0
    csrr s2, minstret
    csrr s3, mcycle
    sub s3, s3, s0
    sub s2, s2, s1
    sd s3, 0(s4)
    sd s2, 8(s4)
    ld ra, 0(sp)
    ld s0, 8(sp)
    ld s1, 16(sp)
    ld s2, 24(sp)
    ld s3, 32(sp)
    ld s4, 40(sp)
    addi sp, sp, 48
    ret
.globl bench_empty
bench_empty:
    ret

.section .data,"aw",@progbits
.balign 64
    .dword 0              // Give markers distinct addresses from prior sections.
.globl begin_signature, sig_end_canary, end_signature, selfcheck_record
begin_signature:
    .dword 0x58525142454e4331, 1, 147, 6, 0, 3
    .zero 147 * 6 * 8
sig_end_canary:
    .dword 0x51424e43454e4421
end_signature:
    .dword 0
.balign 64
selfcheck_record:
    .dword 0, 0, 0, 0, 0
    .zero 24

.section .tohost,"aw",@progbits
.balign 64
.globl tohost, fromhost
tohost: .dword 0
fromhost: .dword 0
.section .bss
.balign 64
    .space 8192
stack_top:
