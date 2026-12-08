    .section .data,"aw",@progbits
    .balign 64
    .globl xtile_a
xtile_a:
    .byte -6, -1, 4, -4, 1, 6, -2, 3, -5, 0, 5, -3, 2, -6, -1, 4, -4, 1, 6, -2
    .byte -3, 2, -6, -1, 4, -4, 1, 6, -2, 3, -5, 0, 5, -3, 2, -6, -1, 4, -4, 1
    .byte 0, 5, -3, 2, -6, -1, 4, -4, 1, 6, -2, 3, -5, 0, 5, -3, 2, -6, -1, 4
    .byte 3, -5, 0, 5, -3, 2, -6, -1, 4, -4, 1, 6, -2, 3, -5, 0, 5, -3, 2, -6
    .byte 6, -2, 3, -5, 0, 5, -3, 2, -6, -1, 4, -4, 1, 6, -2, 3, -5, 0, 5, -3
    .byte -4, 1, 6, -2, 3, -5, 0, 5, -3, 2, -6, -1, 4, -4, 1, 6, -2, 3, -5, 0
    .byte -1, 4, -4, 1, 6, -2, 3, -5, 0, 5, -3, 2, -6, -1, 4, -4, 1, 6, -2, 3
    .byte 2, -6, -1, 4, -4, 1, 6, -2, 3, -5, 0, 5, -3, 2, -6, -1, 4, -4, 1, 6
    .balign 64
    .globl xtile_bt
xtile_bt:
    .byte -5, -3, -1, 1, 3, 5, -4, -2, 0, 2, 4, -5, -3, -1, 1, 3, 5, -4, -2, 0
    .byte 2, 4, -5, -3, -1, 1, 3, 5, -4, -2, 0, 2, 4, -5, -3, -1, 1, 3, 5, -4
    .byte -2, 0, 2, 4, -5, -3, -1, 1, 3, 5, -4, -2, 0, 2, 4, -5, -3, -1, 1, 3
    .byte 5, -4, -2, 0, 2, 4, -5, -3, -1, 1, 3, 5, -4, -2, 0, 2, 4, -5, -3, -1
    .byte 1, 3, 5, -4, -2, 0, 2, 4, -5, -3, -1, 1, 3, 5, -4, -2, 0, 2, 4, -5
    .byte -3, -1, 1, 3, 5, -4, -2, 0, 2, 4, -5, -3, -1, 1, 3, 5, -4, -2, 0, 2
    .byte 4, -5, -3, -1, 1, 3, 5, -4, -2, 0, 2, 4, -5, -3, -1, 1, 3, 5, -4, -2
    .byte 0, 2, 4, -5, -3, -1, 1, 3, 5, -4, -2, 0, 2, 4, -5, -3, -1, 1, 3, 5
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
    .word 70, 78, -68, -27, 58, -11, -36, -17
    .word -65, 84, 46, -91, -8, 31, -29, -12
    .word -5, -53, 108, 27, -87, 8, 4, -33
    .word 29, -21, -38, 132, 16, -67, 37, -2
    .word -2, 37, -67, 16, 132, -38, -21, 29
    .word -33, 4, 8, -87, 27, 108, -53, -5
    .word -12, -29, 31, -8, -91, 46, 84, -65
    .word -17, -36, -11, 58, -27, -68, 78, 70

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
