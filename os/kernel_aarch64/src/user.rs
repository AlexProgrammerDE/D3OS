//! EL0 uses SVC #0 with the D3OS call number in x8 and the result in x0.

use crate::bcm2711::Uart;
use crate::exceptions::ExceptionFrame;
use crate::memory::PAGE;
use crate::mmu::{USER_CODE, USER_TOP};
use crate::{scheduler, timer};
use core::fmt::Write;
use syscall::SystemCall;
use syscall::return_vals::Errno;

core::arch::global_asm!(
    include_str!("hello.S"),
    pid = const SystemCall::ProcessId as u16,
    time = const SystemCall::GetSystemTime as u16,
    write = const SystemCall::TerminalWriteOutput as u16,
    exit = const SystemCall::ProcessExit as u16,
    invalid = const -(Errno::EINVAL as isize),
    unsupported = const -(Errno::ENOTSUP as isize),
);

fn process_id(destination: usize) -> isize {
    // ProcessId writes a u128 into the caller's writable memory.
    if !(USER_TOP - PAGE..=USER_TOP - size_of::<u128>()).contains(&destination) {
        return Errno::EINVAL as isize;
    }
    unsafe { (destination as *mut u128).write_unaligned(scheduler::process_id() as u128) };
    0
}

fn write(address: usize, length: usize) -> isize {
    // Each readable region occupies one page. Never follow a user pointer
    // into the guard page, a privileged mapping or past the end of RAM.
    let page = address & !(PAGE - 1);
    if (page != USER_CODE && page != USER_TOP - PAGE) || length > PAGE - (address - page) {
        return Errno::EINVAL as isize;
    }
    // The caller is suspended and its page tables stay active until return.
    let bytes = unsafe { core::slice::from_raw_parts(address as *const u8, length) };
    let mut uart = Uart::get();
    for &byte in bytes {
        uart.write_byte(byte);
    }
    length as isize
}

#[unsafe(no_mangle)]
extern "C" fn handle_user_sync(frame: &mut ExceptionFrame, esr: u64) -> usize {
    if esr >> 26 != 0x15 || esr & 0xffff != 0 {
        let _ = writeln!(Uart::get(), "EL0 fault in process {}: ESR={esr:#x}", scheduler::process_id());
        return scheduler::exit();
    }
    let result = match frame.x[8] {
        n if n == SystemCall::ProcessId as u64 => process_id(frame.x[0] as usize),
        n if n == SystemCall::GetSystemTime as u64 => (timer::ticks() * 1000 / timer::HZ) as isize,
        n if n == SystemCall::TerminalWriteOutput as u64 => write(frame.x[0] as usize, frame.x[1] as usize),
        n if n == SystemCall::ProcessExit as u64 => {
            let _ = writeln!(Uart::get(), "EL0 process {} exited", scheduler::process_id());
            return scheduler::exit();
        }
        _ => Errno::ENOTSUP as isize,
    };
    frame.x[0] = result as u64;
    frame as *mut ExceptionFrame as usize
}
