//! Entry point of the kernel.
//!
//! The Raspberry Pi 4 firmware starts the boot core at the first byte of kernel8.img, with the address of the
//! device tree in x0. It normally holds the other cores in its own spin loop, but we park them here too,
//! in case they arrive anyway (e.g. with a different firmware or emulator).

core::arch::global_asm!(
    r#"
.section .text.boot, "ax"
.global _start
_start:
    // Park every core except core 0. x0 holds the device tree address and must stay untouched.
    mrs     x1, mpidr_el1
    and     x1, x1, #0xff
    cbz     x1, 2f
1:  wfe
    b       1b

    // Set up the boot stack.
2:  adrp    x1, __boot_stack_top
    add     x1, x1, :lo12:__boot_stack_top
    mov     sp, x1

    // Clear .bss.
    adrp    x1, __bss_start
    add     x1, x1, :lo12:__bss_start
    adrp    x2, __bss_end
    add     x2, x2, :lo12:__bss_end
3:  cmp     x1, x2
    b.hs    4f
    str     xzr, [x1], #8
    b       3b

    // Jump to Rust, passing the device tree address in x0.
4:  bl      kernel_main
    b       1b
"#
);
