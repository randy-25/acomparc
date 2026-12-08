OUTPUT_ARCH(riscv)
ENTRY(_start)
SECTIONS
{
  . = 0x80000000;
  .text : { *(.text.init) *(.text .text.*) }
  . = ALIGN(0x1000);
  .tohost : { *(.tohost) }
  . = ALIGN(16);
  .rodata : { *(.rodata .rodata.*) }
  .data : { *(.data .data.*) }
  . = ALIGN(16);
  .bss (NOLOAD) : { *(.bss .bss.*) *(COMMON) }
  _end = .;
  /DISCARD/ : { *(.comment) *(.eh_frame*) *(.note*) }
}
