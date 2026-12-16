//! Serial shell running in its own EL0 address space.
#![no_std]
#![no_main]

use core::fmt::{self, Write};
use naming::shared_types::{FileType, OpenOptions, RawDirent};
use syscall::{
    SystemCall::{self, *},
    return_vals::Errno,
    syscall,
};

struct Console;

impl Console {
    fn write_bytes(&mut self, bytes: &[u8]) -> Result<(), Errno> {
        for line in bytes.split_inclusive(|&byte| byte == b'\n') {
            let text = line.strip_suffix(b"\n").unwrap_or(line);
            if !text.is_empty() {
                syscall(TerminalWriteOutput, &[text.as_ptr() as usize, text.len()])?;
            }
            if line.ends_with(b"\n") {
                syscall(TerminalWriteOutput, &[b"\r\n".as_ptr() as usize, 2])?;
            }
        }
        Ok(())
    }
}

impl Write for Console {
    fn write_str(&mut self, text: &str) -> fmt::Result {
        self.write_bytes(text.as_bytes()).map_err(|_| fmt::Error)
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
        Err(_) => {
            let _ = writeln!(uart, "Cannot read report");
        }
    }
}

fn list(uart: &mut Console, fd: usize) -> Result<(), Errno> {
    let mut entry = RawDirent::new();
    while syscall(Readdir, &[fd, entry.as_mut_ptr() as usize, size_of::<RawDirent>()])? != 0 {
        let len = entry.d_name.iter().position(|&b| b == 0).ok_or(Errno::EBADSTR)?;
        let name = core::str::from_utf8(&entry.d_name[..len]).map_err(|_| Errno::EBADSTR)?;
        let suffix = if entry.d_type == FileType::Directory as usize { "/" } else { "" };
        let _ = writeln!(uart, "{name}{suffix}");
    }
    Ok(())
}

fn cat(uart: &mut Console, fd: usize) -> Result<(), Errno> {
    let mut buffer = [0u8; 64];
    loop {
        let len = syscall(Read, &[fd, buffer.as_mut_ptr() as usize, buffer.len()])?;
        if len == 0 {
            return Ok(());
        }
        // Write raw bytes so a UTF-8 character can cross a read boundary.
        uart.write_bytes(&buffer[..len])?;
    }
}

fn file_command(uart: &mut Console, path: &str, directory: bool) {
    let mut name = [0u8; 129];
    name[..path.len()].copy_from_slice(path.as_bytes());
    let flags = if directory { OpenOptions::DIRECTORY } else { OpenOptions::READONLY };
    let result = syscall(Open, &[name.as_ptr() as usize, flags.bits()]).and_then(|fd| {
        let result = if directory { list(uart, fd) } else { cat(uart, fd) };
        syscall(Close, &[fd])?;
        result
    });
    if let Err(error) = result {
        let message = match error {
            Errno::ENOENT => "No such file or directory",
            Errno::ENOTDIR => "Not a directory",
            Errno::EISDIR => "Is a directory",
            Errno::ENOHANDLES => "No initrd available",
            Errno::EINVAL => "Invalid path",
            _ => "Cannot read file",
        };
        let _ = writeln!(uart, "{path}: {message}");
    }
}

fn execute(uart: &mut Console, command: &str) {
    match command {
        "" => {}
        "help" => {
            let _ = writeln!(uart, "help  ls [DIR]  cat FILE  ps  threads  echo TEXT  run NAME  exit");
            let _ = writeln!(uart, "You can also type a program name from ls.");
        }
        "threads" => report(uart, WorkerStatus),
        "ps" => report(uart, ProcessStatus),
        "ls" => file_command(uart, "/bin", true),
        _ if command.starts_with("ls ") => file_command(uart, command[3..].trim(), true),
        "cat" => {
            let _ = writeln!(uart, "Usage: cat FILE");
        }
        _ if command.starts_with("cat ") => file_command(uart, command[4..].trim(), false),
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
