//! EL1 exception vectors. Kernel and user contexts share the same exception return path.

use crate::bcm2711::Uart;
use core::fmt::Write;

/// Layout shared with the IRQ entry and return code below. SP points to
/// the frame itself. The soft-float kernel does not use SIMD registers.
#[repr(C, align(16))]
pub struct ExceptionFrame {
    pub x: [u64; 31],
    elr: u64,
    spsr: u64,
    user_sp: u64,
}

impl ExceptionFrame {
    pub fn user() -> Self {
        Self {
            x: [0; 31],
            elr: crate::mmu::USER_CODE as u64,
            spsr: 0x340, // EL0t, IRQs enabled
            user_sp: crate::mmu::USER_TOP as u64,
        }
    }

    pub fn new(entry: extern "C" fn(usize) -> !, id: usize) -> Self {
        // EL1h with IRQs enabled, and debug, SError and FIQ masked.
        let mut frame = Self {
            x: [0; 31],
            elr: entry as usize as u64,
            spsr: 0x345,
            user_sp: 0,
        };
        frame.x[0] = id as u64;
        frame
    }
}

core::arch::global_asm!(
    r#"
.section .text.vectors, "ax"
.balign 2048
.global vectors
vectors:
    // Four groups of four 128-byte slots. Handle AArch64 EL0 traps and IRQs from EL0 or EL1h.
    .macro vector number
    .if \number == 8
        b       user_sync
    .elseif (\number == 5) || (\number == 9)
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

    .macro save_frame
    stp     x0, x1, [sp, #-{frame_size}]!
    stp     x2, x3, [sp, #16]
    stp     x4, x5, [sp, #32]
    stp     x6, x7, [sp, #48]
    stp     x8, x9, [sp, #64]
    stp     x10, x11, [sp, #80]
    stp     x12, x13, [sp, #96]
    stp     x14, x15, [sp, #112]
    stp     x16, x17, [sp, #128]
    stp     x18, x19, [sp, #144]
    stp     x20, x21, [sp, #160]
    stp     x22, x23, [sp, #176]
    stp     x24, x25, [sp, #192]
    stp     x26, x27, [sp, #208]
    stp     x28, x29, [sp, #224]
    mrs     x1, elr_el1
    mrs     x2, spsr_el1
    stp     x30, x1, [sp, #240]
    mrs     x3, sp_el0
    stp     x2, x3, [sp, #256]
    mov     x0, sp
    .endm

user_sync:
    save_frame
    mrs     x1, esr_el1
    bl      handle_user_sync
    b       restore

irq:
    save_frame
    bl      handle_irq
restore:
    mov     sp, x0
    clrex

    ldp     x2, x3, [sp, #256]
    msr     sp_el0, x3
    ldp     x30, x1, [sp, #240]
    msr     spsr_el1, x2
    msr     elr_el1, x1
    ldp     x28, x29, [sp, #224]
    ldp     x26, x27, [sp, #208]
    ldp     x24, x25, [sp, #192]
    ldp     x22, x23, [sp, #176]
    ldp     x20, x21, [sp, #160]
    ldp     x18, x19, [sp, #144]
    ldp     x16, x17, [sp, #128]
    ldp     x14, x15, [sp, #112]
    ldp     x12, x13, [sp, #96]
    ldp     x10, x11, [sp, #80]
    ldp     x8, x9, [sp, #64]
    ldp     x6, x7, [sp, #48]
    ldp     x4, x5, [sp, #32]
    ldp     x2, x3, [sp, #16]
    ldp     x0, x1, [sp], #{frame_size}
    eret
"#,
    frame_size = const size_of::<ExceptionFrame>(),
);

#[unsafe(no_mangle)]
extern "C" fn fatal_exception(slot: u64, esr: u64, elr: u64, far: u64) -> ! {
    let _ = writeln!(Uart::get(), "Exception vector {slot}: ESR={esr:#x} ELR={elr:#x} FAR={far:#x}");
    crate::halt()
}
