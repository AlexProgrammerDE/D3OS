ENTRY(_start)

SECTIONS {
    /* The Raspberry Pi firmware loads kernel8.img to this address and jumps to its first byte. */
    . = 0x80000;

    .text : {
        KEEP(*(.text.boot))
        *(.text .text.*)
    }

    .rodata : ALIGN(8) {
        *(.rodata .rodata.*)
    }

    .data : ALIGN(8) {
        *(.data .data.*)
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
    .boot_stack (NOLOAD) : ALIGN(16) {
        . += 64K;
        __boot_stack_top = .;
    }

    /DISCARD/ : {
        *(.comment)
        *(.note .note.*)
        *(.eh_frame .eh_frame_hdr)
    }
}
