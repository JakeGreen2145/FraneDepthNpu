ENTRY(tl_entry)
SECTIONS {
 . = 0xf1ff0000;
 .payload : { *(.text.rg_entry) *(.text*) *(.rodata*) }
 .data : { *(.data*) *(.sdata*) }
 .bss : { *(.bss*) *(.sbss*) *(COMMON) }
 ASSERT(SIZEOF(.payload) <= 0x4f80, "zipdepth image overlaps its seal vector (20 KiB reservation)")
 ASSERT(SIZEOF(.data) == 0, "zipdepth image must be read-only")
 ASSERT(SIZEOF(.bss) == 0, "zipdepth image must not depend on BSS")
 /DISCARD/ : { *(.comment) *(.note*) *(.eh_frame*) }
}
