// One architectural test image for both Spike and CV-Wally.
// All instructions are 32 bits, including instructions skipped by the trap handler.
.option norvc
.option norelax
.equ SLOT_BANK_BYTES, 19 * 8
.section .text.init
.globl _start
_start:
    la sp, stack_top
    la t0, trap_stack_top
    csrw mscratch, t0
    la t0, trap_handler
    csrw mtvec, t0
    csrw mie, zero
    csrci mstatus, 8
    li s8, 0
    li s1, 0              // dispatch-bank offset; changes only after a checked trap
    la s0, test_records
    la s6, test_records_end
    li s4, 0

next_record:
    beq s0, s6, pipeline_tests
    ld t0, 0(s0)           // operation selector
    ld a0, 8(s0)          // rs1
    ld a1, 16(s0)         // rs2
    ld s2, 24(s0)         // expected destination
    ld s3, 32(s0)         // expected exception cause, or zero
    li a2, 0x8877665544332211
    li s8, 0
    la t1, dispatch_table
    add t1, t1, s1
    slli t0, t0, 3
    add t1, t1, t0
    ld t1, 0(t1)
    jr t1

// Each slot records the precise instruction address for mepc/mtval checks.
.macro SLOT name, word, result=a2
\name:
    la s5, 1f
1:  .word \word
    mv a2, \result
    j verify_record
.endm
SLOT do_cfg,          0x0005005b
SLOT do_zp,           0x00b5105b
SLOT do_scalar,       0x00b5265b
SLOT do_p2,           0x00b5365b
SLOT do_reserved,     0x00b5465b
SLOT do_bad_funct7,   0x02b5265b
SLOT do_bad_cfg_rd,   0x0005065b
SLOT do_bad_cfg_rs2,  0x00b5005b
SLOT do_bad_zp_rd,    0x00b5165b
SLOT do_scalar_x0,    0x00b5205b
SLOT do_p2_x0,        0x00b5305b
SLOT do_scalar_r1,    0x00b5255b, a0
SLOT do_scalar_r2,    0x00b525db, a1
SLOT do_p2_r1,        0x00b5355b, a0
SLOT do_p2_r2,        0x00b535db, a1
SLOT do_scalar_all,   0x00a5255b, a0
SLOT do_p2_all,       0x00a5355b, a0
SLOT do_scalar_same,  0x00a5265b
SLOT do_p2_same,      0x00a5365b

// Wally's watchdog counts trap PCs across different test records. Alternate
// slots after each verified trap so expected faults at a shared slot do not
// resemble recursive trapping. Actual recursive traps never reach record_done
// and therefore continue at the same PC with the watchdog still active.
SLOT do_cfg_b,          0x0005005b
SLOT do_zp_b,           0x00b5105b
SLOT do_scalar_b,       0x00b5265b
SLOT do_p2_b,           0x00b5365b
SLOT do_reserved_b,     0x00b5465b
SLOT do_bad_funct7_b,   0x02b5265b
SLOT do_bad_cfg_rd_b,   0x0005065b
SLOT do_bad_cfg_rs2_b,  0x00b5005b
SLOT do_bad_zp_rd_b,    0x00b5165b
SLOT do_scalar_x0_b,    0x00b5205b
SLOT do_p2_x0_b,        0x00b5305b
SLOT do_scalar_r1_b,    0x00b5255b, a0
SLOT do_scalar_r2_b,    0x00b525db, a1
SLOT do_p2_r1_b,        0x00b5355b, a0
SLOT do_p2_r2_b,        0x00b535db, a1
SLOT do_scalar_all_b,   0x00a5255b, a0
SLOT do_p2_all_b,       0x00a5355b, a0
SLOT do_scalar_same_b,  0x00a5265b
SLOT do_p2_same_b,      0x00a5365b

verify_record:
    mv t2, s2
    mv t3, a2
    bne t2, t3, fail
    snez t2, s3
    mv t3, s8
    bne t2, t3, fail
    beqz s3, record_done
    mv t2, s3
    mv t3, s9
    bne t2, t3, fail
    mv t2, s5
    mv t3, s10
    bne t2, t3, fail
    lwu t2, 0(s5)
    mv t3, s11
    bne t2, t3, fail
record_done:
    beqz s8, no_bank_change
    xori s1, s1, SLOT_BANK_BYTES
no_bank_change:
    addi s0, s0, 40
    addi s4, s4, 1
    j next_record

// Deliberately consecutive instructions exercise the actual CPU forwarding and
// setup ordering. Vector dispatch above is useful for ISA checks but adds gaps.
pipeline_tests:
    li s4, 1000000
    li s8, 0
    li a0, 26             // mode 2, shift 3
    li a1, -5
    .word 0x0005005b      // CFG a0
    .word 0x00b0105b      // SET_ZP x0,a1
    li a0, 20
    li a1, 3
    .word 0x00b5265b      // scalar a2,a0,a1 -> 3
    addi t3, a2, 7        // immediate result consumer
    li t2, 10
    bne t2, t3, fail
    addi s4, s4, 1
    .word 0x00b6265b      // scalar a2,a2,a1 -> -4 (dependent XREQ)
    mv t3, a2
    li t2, -4
    bne t2, t3, fail
    addi s4, s4, 1
    la t0, load_value
    ld a0, 0(t0)
    .word 0x00b5265b      // load -> XREQ -> store
    la t0, stored_result
    sd a2, 0(t0)
    ld t3, 0(t0)
    li t2, 10
    bne t2, t3, fail
    addi s4, s4, 1
    li a0, 0x0000002800000014
    .word 0x00b5365b      // P2 -> immediate integer consumer
    addi t3, a2, 1
    li t2, 0x0a04
    bne t2, t3, fail

    // Train the same branch as not taken, then take it over a CFG instruction.
    // On a misprediction, speculative CFG must not change retained state.
    li t4, 8
branch_test:
    li a0, 26
    .word 0x0005005b
    li a0, 10             // wrong-path value: mode2, shift1
    addi t4, t4, -1
    beqz t4, branch_taken
    .word 0x0005005b
    j branch_test
branch_taken:
    li a0, 20
    .word 0x00b5265b
    mv t3, a2
    li t2, 3
    addi s4, s4, 1
    bne t2, t3, fail
    mv t3, s8
    li t2, 0
    bne t2, t3, fail

    la t0, selfcheck_record
    li t1, 1
    sd t1, 0(t0)
    sd s4, 8(t0)
    fence rw, rw
    // Wally detects SW to tohost; Spike's HTIF interprets value 1 as success.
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
    addi t1, s4, 1
    slli t1, t1, 1
    ori t1, t1, 1
    la t0, tohost
    sw t1, 0(t0)
    j finished

.balign 4
trap_handler:
    // Only these registers and s8..s11 change in the handler. Swap stacks so
    // a fault cannot corrupt the values being checked by the main program.
    csrrw sp, mscratch, sp
    addi sp, sp, -16
    sd t0, 0(sp)
    addi s8, s8, 1
    csrr s9, mcause
    csrr s10, mepc
    csrr s11, mtval
    addi t0, s10, 4
    csrw mepc, t0
    ld t0, 0(sp)
    addi sp, sp, 16
    csrrw sp, mscratch, sp
    mret

.section .rodata
.balign 8
dispatch_table:
    .dword do_cfg, do_zp, do_scalar, do_p2
    .dword do_reserved, do_bad_funct7, do_bad_cfg_rd, do_bad_cfg_rs2
    .dword do_bad_zp_rd, do_scalar_x0, do_p2_x0
    .dword do_scalar_r1, do_scalar_r2, do_p2_r1, do_p2_r2
    .dword do_scalar_all, do_p2_all, do_scalar_same, do_p2_same
dispatch_table_b:
    .dword do_cfg_b, do_zp_b, do_scalar_b, do_p2_b
    .dword do_reserved_b, do_bad_funct7_b, do_bad_cfg_rd_b, do_bad_cfg_rs2_b
    .dword do_bad_zp_rd_b, do_scalar_x0_b, do_p2_x0_b
    .dword do_scalar_r1_b, do_scalar_r2_b, do_p2_r1_b, do_p2_r2_b
    .dword do_scalar_all_b, do_p2_all_b, do_scalar_same_b, do_p2_same_b
.if (dispatch_table_b - dispatch_table) != SLOT_BANK_BYTES
    .error "Dispatch-bank size mismatch"
.endif
load_value: .dword 40
.include "vectors.inc"

.section .tohost,"aw",@progbits
.balign 64
.globl tohost, fromhost
tohost: .dword 0
fromhost: .dword 0

.section .data
.balign 8
.globl selfcheck_record, begin_signature, end_signature, sig_end_canary
// Wally extracts labels from objdump, which emits one label per address.
// Keep the required markers distinct, including the preceding rodata end.
    .dword 0
begin_signature:
    .dword 0
selfcheck_record: .dword 0, 0, 0, 0, 0
sig_end_canary:
    .dword 0
end_signature:
    .dword 0
stored_result: .dword 0

.section .bss
.balign 16
    .space 1024
stack_top:
    .space 256
trap_stack_top:
