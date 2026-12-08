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

    .section .bss,"aw",@nobits
    .balign 16
bench_stack:
    .zero 4096
    .globl bench_stack_top
bench_stack_top:
