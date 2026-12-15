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
    li t0, 5
    csrc mcountinhibit, t0
    call main
    li t1, 1
    beqz a0, finish
    li t1, 3
    j finish

    .balign 4
unexpected_trap:
    la t0, selfcheck_record
    csrr t1, mepc
    sd t1, 16(t0)
    csrr t1, mcause
    sd t1, 32(t0)
    li t1, 2

finish:
    la t0, selfcheck_record
    sd t1, 0(t0)
    la t0, signature_status
    sd t1, 0(t0)
#if PROFILE_ONLY
    // Existing Wally compact monitor captures x6 writes between these markers.
    li s11, 2
    li s11, 0x58514201
    la t0, begin_signature
    la t2, end_signature
emit_word:
    ld t1, 0(t0)
    addi t0, t0, 8
    bltu t0, t2, emit_word
    li s11, 0x58514202
#endif
    fence rw, rw
    la t0, signature_status
    ld t1, 0(t0)
    li t2, 1
    beq t1, t2, signal_done
    li t2, 3
signal_done:
    la t0, tohost
    sw t2, 0(t0)
halt:
    j halt

    .section .data,"aw",@progbits
    .balign 64
    .dword 0
    .globl begin_signature, end_signature, full_chain_counters, selfcheck_record
begin_signature:
#if PART_PROFILE
    .dword 0x5041525453563031
    .dword BUILD_XREQR
#else
    .dword 0x5852455146554c4c
#if PROFILE_ONLY
    .dword PROFILE_CASE_COUNT
#else
    .dword 0
#endif
#endif
signature_status:
    .dword 0
full_chain_counters:
#if PART_PROFILE
    // Eight blocks, ten intervals each, two RV64 counters per interval.
    .zero 8 * 10 * 16
#elif PROFILE_ONLY
    .zero PROFILE_CASE_COUNT * 16
#endif
    .dword 0x584652454e442121
end_signature:
    .dword 0
    .balign 64
selfcheck_record:
    .zero 5 * 8

    .section .tohost,"aw",@progbits
    .balign 64
    .globl tohost, fromhost
tohost:   .dword 0
fromhost: .dword 0

    .section .bss
    .balign 64
    .space 8192
stack_top:
