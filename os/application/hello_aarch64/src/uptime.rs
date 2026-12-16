//! Print elapsed time from the D3OS timer.
#![no_std]
#![no_main]

use core::fmt::{self, Write};
use syscall::{SystemCall::*, syscall};

struct Console;

impl Write for Console {
    fn write_str(&mut self, text: &str) -> fmt::Result {
        syscall(TerminalWriteOutput, &[text.as_ptr() as usize, text.len()]).map_err(|_| fmt::Error)?;
        Ok(())
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn _start() -> ! {
    let ms = syscall(GetSystemTime, &[]).unwrap();
    write!(Console, "Uptime: {}.{:03} s\r\n", ms / 1000, ms % 1000).unwrap();
    syscall(ProcessExit, &[]).unwrap();
    unreachable!()
}

#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    unsafe { core::arch::asm!("brk #0", options(noreturn)) }
}
