//! Foreground serial console on the boot thread.

use crate::bcm2711::Uart;
use crate::loader::Program;
use crate::{WORKERS, scheduler, timer};
use core::fmt::Write;
use core::sync::atomic::Ordering::Relaxed;
use tar_no_std::TarArchiveRef;

pub fn run(mut uart: Uart, archive: Option<&TarArchiveRef<'_>>) -> ! {
    let _ = writeln!(uart, "Type help for commands.");
    let mut line = [0u8; 128];
    let mut after_cr = false;
    loop {
        let _ = write!(uart, "d3os> ");
        let mut len = 0;
        let mut error = None;
        loop {
            let Some(input) = uart.read_byte() else {
                unsafe { core::arch::asm!("wfi", options(nostack)) };
                continue;
            };
            let Ok(byte) = input else {
                error = Some("UART receive error");
                continue;
            };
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
                        execute(&mut uart, archive, command);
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
                    uart.write_byte(byte);
                }
                _ => {}
            }
        }
    }
}

fn execute(uart: &mut Uart, archive: Option<&TarArchiveRef<'_>>, command: &str) {
    match command {
        "" => {}
        "help" => {
            let _ = writeln!(uart, "help  ls  threads  echo TEXT  run NAME");
            let _ = writeln!(uart, "You can also type a program name from ls.");
        }
        "threads" => {
            let _ = writeln!(uart, "Timer tick: {}", timer::ticks());
            for (index, progress) in WORKERS.iter().enumerate() {
                let _ = writeln!(
                    uart,
                    "Thread {}: {} runs, last tick {}",
                    index + 1,
                    progress.runs.load(Relaxed),
                    progress.tick.load(Relaxed)
                );
            }
        }
        "echo" => {
            let _ = writeln!(uart);
        }
        _ if command.starts_with("echo ") => {
            let _ = writeln!(uart, "{}", &command[5..]);
        }
        _ => {
            let Some(archive) = archive else {
                let _ = writeln!(uart, "No initrd available");
                return;
            };
            if command == "ls" {
                for file in archive.entries() {
                    if let Some(name) = file.filename().as_str().ok().and_then(|path| path.strip_prefix("bin/")) {
                        let _ = writeln!(uart, "{name}");
                    }
                }
                return;
            }
            let name = command.strip_prefix("run ").unwrap_or(command).trim();
            if name == "run" || name.contains([' ', '/']) {
                let _ = writeln!(uart, "Usage: run NAME");
                return;
            }
            if let Err(reason) = Program::load(archive, name).and_then(|program| scheduler::run(&program)) {
                let _ = writeln!(uart, "Cannot run {name}: {reason}");
            }
        }
    }
}
