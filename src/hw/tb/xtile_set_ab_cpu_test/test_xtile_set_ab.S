# Minimal CPU instruction test. Uses CV-Wally's examples/C/common/test.ld.
# No C runtime or stack is needed because the test makes no function calls.

    .option norvc
    .option norelax
    .section .text.init,"ax",@progbits
    .balign 4
    .globl _start
_start:
    # If decoding fails, preserve trap details and terminate through a self-loop.
    la      t0, xtile_setup_trap
    csrw    mtvec, t0

    # The adjacent producers exercise Wally's existing operand forwarding.
    addi    t0, zero, 256
    addi    t1, zero, 512
    .globl xtile_setup_instruction
xtile_setup_instruction:
    # opcode=custom-0, funct3=set_ab, funct7=0, rd=x0, rs1=x5, rs2=x6
    .insn r 0x0b, 0x1, 0x00, x0, t0, t1

    addi    t2, zero, 1
    .globl xtile_setup_done
xtile_setup_done:
    # With RVC disabled this is 0x0000006f, recognized by the supplied TB.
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

    .section .tohost,"aw",@progbits
    .balign 64
    .globl tohost
tohost:
    .dword  0
    .balign 64
    .globl fromhost
fromhost:
    .dword  0
