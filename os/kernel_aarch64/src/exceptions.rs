//! EL1 exception vectors. Only IRQs from the kernel stack can resume.

use crate::bcm2711::Uart;
use core::fmt::Write;

core::arch::global_asm!(
    r#"
.section .text.vectors, "ax"
.balign 2048
.global vectors
vectors:
    // Four groups of four 128-byte slots. Slot 5 is the IRQ from EL1h.
    .macro vector number
    .if \number == 5
        b       irq
    .else
        mov     x0, #\number
        b       fatal
    .endif
    .balign 128
    .endm
    .irp slot, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
        vector \slot
    .endr

fatal:
    mrs     x1, esr_el1
    mrs     x2, elr_el1
    mrs     x3, far_el1
    b       fatal_exception

irq:
    // Save the registers that an AAPCS64 call can clobber. The kernel
    // uses the soft-float target, so Rust does not use SIMD registers.
    stp     x0, x1, [sp, #-160]!
    stp     x2, x3, [sp, #16]
    stp     x4, x5, [sp, #32]
    stp     x6, x7, [sp, #48]
    stp     x8, x9, [sp, #64]
    stp     x10, x11, [sp, #80]
    stp     x12, x13, [sp, #96]
    stp     x14, x15, [sp, #112]
    stp     x16, x17, [sp, #128]
    stp     x18, x30, [sp, #144]
    bl      handle_irq
    ldp     x18, x30, [sp, #144]
    ldp     x16, x17, [sp, #128]
    ldp     x14, x15, [sp, #112]
    ldp     x12, x13, [sp, #96]
    ldp     x10, x11, [sp, #80]
    ldp     x8, x9, [sp, #64]
    ldp     x6, x7, [sp, #48]
    ldp     x4, x5, [sp, #32]
    ldp     x2, x3, [sp, #16]
    ldp     x0, x1, [sp], #160
    eret
"#
);

#[unsafe(no_mangle)]
extern "C" fn fatal_exception(slot: u64, esr: u64, elr: u64, far: u64) -> ! {
    let _ = writeln!(Uart::get(), "Exception vector {slot}: ESR={esr:#x} ELR={elr:#x} FAR={far:#x}");
    crate::halt()
}
