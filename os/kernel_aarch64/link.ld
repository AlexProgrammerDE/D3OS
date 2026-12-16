ENTRY(_start)

SECTIONS {
    /* The Raspberry Pi firmware loads kernel8.img to this address and jumps to its first byte. */
    . = 0x80000;

    __text_start = .;
    .text : {
        KEEP(*(.text.boot))
        *(.text .text.*)
    }

    .rodata : ALIGN(4096) {
        __rodata_start = .;
        *(.rodata .rodata.*)
    }

    .data : ALIGN(4096) {
        __data_start = .;
        *(.data .data.*)
        *(.got .got.*)
    }

    /* Not part of kernel8.img. The boot code clears it. Start and end are 16-byte aligned, so it can be cleared in 8-byte steps. */
    .bss (NOLOAD) : ALIGN(16) {
        __bss_start = .;
        *(.bss .bss.*)
        *(COMMON)
        . = ALIGN(16);
        __bss_end = .;
    }

    /* Stack of the boot core. It grows down from __boot_stack_top. */
    .boot_stack (NOLOAD) : ALIGN(4096) {
        . += 4096; /* Unmapped guard page. */
        __boot_stack_bottom = .;
        . += 64K;
        __boot_stack_top = .;
    }

    ASSERT(__boot_stack_top <= 0x200000, "Kernel exceeds the first 2 MiB page table")

    /* The controller follows physical pointers into uncached RAM. */
    .dma 0x02000000 (NOLOAD) : { *(.dma .dma.*) }
    ASSERT(SIZEOF(.dma) <= 0x200000, "DMA buffers exceed reserved block")

    /DISCARD/ : {
        *(.comment)
        *(.note .note.*)
        *(.eh_frame .eh_frame_hdr)
    }
}
