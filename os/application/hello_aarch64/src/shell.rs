//! Serial shell running in its own EL0 address space.
#![no_std]
#![no_main]

use core::fmt::{self, Write};
use syscall::{
    SystemCall::{self, *},
    return_vals::Errno,
    syscall,
};

struct Console;

impl Write for Console {
    fn write_str(&mut self, text: &str) -> fmt::Result {
        for line in text.split_inclusive('\n') {
            let bytes = line.strip_suffix('\n').unwrap_or(line);
            if !bytes.is_empty() {
                syscall(TerminalWriteOutput, &[bytes.as_ptr() as usize, bytes.len()]).map_err(|_| fmt::Error)?;
            }
            if line.ends_with('\n') {
                syscall(TerminalWriteOutput, &[b"\r\n".as_ptr() as usize, 2]).map_err(|_| fmt::Error)?;
            }
        }
        Ok(())
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn _start() -> ! {
    let mut uart = Console;
    let mut id = 0u128;
    syscall(ProcessId, &[&raw mut id as usize]).unwrap();
    let _ = writeln!(uart, "D3OS shell (PID {id})");
    let _ = writeln!(uart, "Type help for commands.");
    let mut line = [0u8; 128];
    let mut after_cr = false;
    loop {
        let _ = write!(uart, "d3os> ");
        let mut len = 0;
        let mut error = None;
        loop {
            let mut byte = 0u8;
            match syscall(TerminalReadInput, &[&raw mut byte as usize, 1, 2]) {
                Ok(1) => {}
                Err(Errno::EAGAIN) => continue,
                _ => {
                    error = Some("UART receive error");
                    continue;
                }
            }
            let skip = after_cr && byte == b'\n';
            after_cr = byte == b'\r';
            if skip {
                continue;
            }
            match byte {
                b'\r' | b'\n' => {
                    let _ = writeln!(uart);
                    if let Some(reason) = error {
                        let _ = writeln!(uart, "{reason}");
                    } else {
                        // Only printable ASCII enters the line buffer.
                        let command = core::str::from_utf8(&line[..len]).unwrap().trim();
                        execute(&mut uart, command);
                    }
                    break;
                }
                3 => {
                    let _ = writeln!(uart, "^C");
                    break;
                }
                // Do not execute a truncated command after a receive error.
                _ if error.is_some() => continue,
                8 | 127 if len > 0 => {
                    len -= 1;
                    let _ = write!(uart, "\x08 \x08");
                }
                b' '..=b'~' if len == line.len() => error = Some("Command too long"),
                b' '..=b'~' => {
                    line[len] = byte;
                    len += 1;
                    let _ = uart.write_char(byte as char);
                }
                _ => {}
            }
        }
    }
}

fn report(uart: &mut Console, call: SystemCall) {
    let mut buffer = [0u8; 1024];
    match syscall(call, &[buffer.as_mut_ptr() as usize, buffer.len()]) {
        Ok(len) => {
            let _ = uart.write_str(core::str::from_utf8(&buffer[..len]).unwrap());
        }
        Err(Errno::ENOHANDLES) => {
            let _ = writeln!(uart, "No initrd available");
        }
        Err(_) => {
            let _ = writeln!(uart, "Cannot read report");
        }
    }
}

fn execute(uart: &mut Console, command: &str) {
    match command {
        "" => {}
        "help" => {
            let _ = writeln!(uart, "help  ls  ps  threads  echo TEXT  run NAME  exit");
            let _ = writeln!(uart, "You can also type a program name from ls.");
        }
        "threads" => report(uart, WorkerStatus),
        "ps" => report(uart, ProcessStatus),
        "ls" => report(uart, InitrdList),
        "exit" => {
            syscall(ProcessExit, &[]).unwrap();
        }
        "echo" => {
            let _ = writeln!(uart);
        }
        _ if command.starts_with("echo ") => {
            let _ = writeln!(uart, "{}", &command[5..]);
        }
        _ => {
            let name = command.strip_prefix("run ").unwrap_or(command).trim();
            if name == "run" || name.contains([' ', '/']) {
                let _ = writeln!(uart, "Usage: run NAME");
                return;
            }
            match syscall(ProcessExecuteBinary, &[name.as_ptr() as usize, name.len()]) {
                Ok(pid) => {
                    syscall(ThreadJoin, &[pid]).unwrap();
                }
                Err(error) => {
                    let reason = match error {
                        Errno::ENOENT => "missing executable",
                        Errno::ENOHANDLES => "no initrd available",
                        Errno::EINVAL => "invalid executable",
                        Errno::ENOMEM => "not enough memory",
                        _ => "process error",
                    };
                    let _ = writeln!(uart, "Cannot run {name}: {reason}");
                }
            }
        }
    }
}

#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    unsafe { core::arch::asm!("brk #0", options(noreturn)) }
}
