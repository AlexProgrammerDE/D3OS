//! Entry point of the kernel.
//!
//! The Raspberry Pi 4 firmware starts the boot core at the first byte of kernel8.img, with the address of the
//! boot data in x0. It normally holds the other cores in its own spin loop, but we park them here too,
//! in case they arrive anyway (e.g. with a different firmware or emulator).

core::arch::global_asm!(
    r#"
.section .text.boot, "ax"
.global _start
_start:
    // Park every core except core 0. x0 holds the boot data address and must stay untouched.
    mrs     x1, mpidr_el1
    and     x1, x1, #0xff
    cbz     x1, 2f
1:  wfe
    b       1b

.global secondary_entry
secondary_entry:
    // Only the firmware spin table uses this entry point.
    mov     x0, #0
    // The firmware can enter at EL2 or directly at EL1.
2:  msr     daifset, #0xf
    mrs     x1, CurrentEL
    cmp     x1, #4
    b.eq    enter_el1
    cmp     x1, #8
    b.ne    1b

    // Run EL1 in AArch64 and deliver interrupts there. Use the physical
    // counter as the time base for the EL1 virtual timer.
    mov     x1, #(1 << 31)
    msr     hcr_el2, x1
    mov     x1, #3
    msr     cnthctl_el2, x1
    msr     cntvoff_el2, xzr
    mov     x1, #0x3c5          // EL1h with D, A, I and F masked
    msr     spsr_el2, x1
    adr     x1, enter_el1
    msr     elr_el2, x1
    eret

enter_el1:
    msr     spsel, #1
    // Set the required RES1 bits and leave translation and caches off.
    mov     x1, #0x0800
    movk    x1, #0x30d0, lsl #16
    msr     sctlr_el1, x1
    adr     x1, vectors
    msr     vbar_el1, x1
    isb
    cbnz    x0, primary_stack
    mrs     x0, mpidr_el1
    and     x0, x0, #3
    adrp    x1, secondary_stacks
    add     x1, x1, :lo12:secondary_stacks
    ldr     x1, [x1, x0, lsl #3]
    mov     sp, x1
    bl      secondary_main
primary_stack:
    adrp    x1, __boot_stack_top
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

    // Jump to Rust, passing the boot data address in x0.
4:  bl      kernel_main
    b       1b
"#
);
