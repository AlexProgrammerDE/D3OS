//! Serial shell running in its own EL0 address space.
#![no_std]
#![no_main]

use core::fmt::Write;
use hello_aarch64::{Console, file_command, file_error, report};
use syscall::{SystemCall::*, return_vals::Errno, syscall};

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

fn execute(uart: &mut Console, command: &str) {
    let (verb, args) = command.split_once(' ').unwrap_or((command, ""));
    if matches!(verb, "ls" | "cat" | "mkdir" | "touch" | "rm" | "write" | "seek") {
        let args = if verb == "ls" && args.is_empty() { "/bin" } else { args.trim_start() };
        if let Err(error) = file_command(uart, verb, args) {
            file_error(uart, args.split(' ').next().unwrap_or_default(), error);
        }
        return;
    }
    if verb == "remote" {
        match args {
            "on" | "off" => {
                let enabled = args == "on";
                let msg = if syscall(RemoteDiagnostics, &[enabled as usize]).is_err() {
                    "Network unavailable"
                } else if enabled {
                    "Read-only diagnostics on TCP 8023 for 60 seconds"
                } else {
                    "Remote diagnostics off"
                };
                let _ = writeln!(uart, "{msg}");
            }
            _ => {
                let _ = writeln!(uart, "Usage: remote on|off");
            }
        }
        return;
    }
    if verb == "desktop" {
        let page = match args {
            "off" => 0,
            "" | "system" => 1,
            "tasks" => 2,
            "network" => 3,
            _ => {
                let _ = writeln!(uart, "Usage: desktop [system|tasks|network|off]");
                return;
            }
        };
        match syscall(Desktop, &[page]) {
            Ok(0) => {
                let _ = writeln!(uart, "HDMI console");
            }
            Ok(_) => {
                let _ = writeln!(uart, "HDMI desktop. Type desktop off to return.");
            }
            Err(_) => {
                let _ = writeln!(uart, "Desktop unavailable");
            }
        }
        return;
    }
    if verb == "dns" {
        if syscall(Resolve, &[args.as_ptr() as usize, args.len()]).is_ok() {
            let _ = writeln!(uart, "Use ip to read the DNS result");
        } else {
            let _ = writeln!(uart, "Cannot start DNS query");
        }
        return;
    }
    if verb == "gpio" {
        let mut words = args.split_whitespace();
        let pin = words.next().and_then(|s| s.parse::<usize>().ok());
        let mode = match words.next() {
            None => 0,
            Some("in") => 1,
            Some("low") => 2,
            Some("high") => 3,
            _ => 4,
        };
        if let Some(pin) = pin
            && words.next().is_none()
            && mode < 4
        {
            match syscall(Gpio, &[pin, mode]) {
                Ok(level) => {
                    let _ = writeln!(uart, "GPIO{pin} = {level}");
                }
                Err(_) => {
                    let _ = writeln!(uart, "GPIO{pin} unavailable");
                }
            }
        } else {
            let _ = writeln!(uart, "Usage: gpio PIN [in|low|high]");
        }
        return;
    }
    match command {
        "" => {}
        "help" => {
            let _ = writeln!(
                uart,
                "help  desktop  cores  remote on|off  nettest  dns NAME  ip  usb  board  gpio PIN [in|low|high]  ls [DIR]  cat FILE  ps  threads  echo TEXT  run NAME [TEXT]  exit"
            );
            let _ = writeln!(uart, "mkdir DIR  touch FILE  write FILE TEXT  seek FILE OFFSET [TEXT]  rm PATH");
            let _ = writeln!(uart, "Use /tmp for temporary files and /sd for a mounted FAT32 volume.");
            let _ = writeln!(uart, "You can also type a program name from ls.");
        }
        "board" => report(uart, BoardStatus),
        "usb" => report(uart, UsbStatus),
        "ip" => report(uart, GetIpAddresses),
        "nettest" => {
            let result = if syscall(NetworkTest, &[]).is_ok() { "passed" } else { "failed" };
            let _ = writeln!(uart, "TCP loopback {result}");
        }
        "cores" => report(uart, CoreStatus),
        "threads" => report(uart, WorkerStatus),
        "ps" => report(uart, ProcessStatus),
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
            let line = command.strip_prefix("run ").unwrap_or(command).trim();
            let (name, args) = line.split_once(' ').unwrap_or((line, ""));
            if name == "run" || name.contains('/') {
                let _ = writeln!(uart, "Usage: run NAME");
                return;
            }
            match syscall(ProcessExecuteBinary, &[name.as_ptr() as usize, name.len(), args.as_ptr() as usize, args.len()]) {
                Ok(pid) => {
                    syscall(ThreadJoin, &[pid]).unwrap();
                    let mut reply = [0; 128];
                    if let Ok(n) = syscall(ReceiveMessage, &[reply.as_mut_ptr() as usize, reply.len()])
                        && n > 0
                    {
                        let _ = uart.write_bytes(&reply[..n]);
                        let _ = writeln!(uart);
                    }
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
