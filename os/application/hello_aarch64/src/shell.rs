//! Serial shell running in its own EL0 address space.
#![no_std]
#![no_main]

use core::fmt::{self, Write};
use naming::shared_types::{FileType, OpenOptions, RawDirent, SeekOrigin};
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

fn file_command(uart: &mut Console, command: &str, args: &str) -> Result<(), Errno> {
    let (path, rest) = args.split_once(' ').unwrap_or((args, ""));
    let rest = rest.trim_start();
    if path.is_empty() || (!matches!(command, "write" | "seek") && !rest.is_empty()) {
        return Err(Errno::EINVAL);
    }
    let mut name = [0u8; 129];
    name[..path.len()].copy_from_slice(path.as_bytes());
    let ptr = name.as_ptr() as usize;
    let mut offset = None;
    let mut text = None;
    let flags = match command {
        "mkdir" => return syscall(MkDir, &[ptr]).map(|_| ()),
        "touch" => return syscall(Touch, &[ptr]).map(|_| ()),
        "rm" => return syscall(Unlink, &[ptr]).map(|_| ()),
        "ls" => OpenOptions::DIRECTORY,
        "write" => {
            if rest.is_empty() {
                return Err(Errno::EINVAL);
            }
            text = Some(rest);
            OpenOptions::READWRITE | OpenOptions::CREATE | OpenOptions::TRUNCATE
        }
        "seek" => {
            let (position, patch) = rest.split_once(' ').unwrap_or((rest, ""));
            offset = Some(position.parse::<usize>().map_err(|_| Errno::EINVAL)?);
            if patch.is_empty() {
                OpenOptions::READONLY
            } else {
                text = Some(patch.trim_start());
                OpenOptions::READWRITE
            }
        }
        _ => OpenOptions::READONLY,
    };
    let fd = syscall(Open, &[ptr, flags.bits()])?;
    let result = (|| {
        if let Some(position) = offset {
            syscall(Seek, &[fd, position, SeekOrigin::Start as usize])?;
        }
        if let Some(text) = text {
            syscall(Write, &[fd, text.as_ptr() as usize, text.len()])?;
            if command == "write" {
                syscall(Write, &[fd, b"\n".as_ptr() as usize, 1])?;
            }
            Ok(())
        } else if command == "ls" {
            list(uart, fd)
        } else {
            cat(uart, fd)
        }
    })();
    syscall(Close, &[fd])?;
    result
}

fn file_error(uart: &mut Console, path: &str, error: Errno) {
    let message = match error {
        Errno::ENOENT => "No such file or directory",
        Errno::ENOTDIR => "Not a directory",
        Errno::EISDIR => "Is a directory",
        Errno::ENOHANDLES => "No initrd available",
        Errno::EINVAL => "Invalid path or arguments",
        Errno::ERDONLY => "Read-only file system",
        Errno::EEXIST => "Already exists",
        Errno::ENOTEMPTY => "Directory not empty",
        Errno::EBUSY => "File is in use",
        Errno::ENOMEM => "Storage limit reached",
        _ => "File operation failed",
    };
    let _ = writeln!(uart, "{path}: {message}");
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
                "help  cores  remote on|off  nettest  dns NAME  ip  usb  board  gpio PIN [in|low|high]  ls [DIR]  cat FILE  ps  threads  echo TEXT  run NAME [TEXT]  exit"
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

#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    unsafe { core::arch::asm!("brk #0", options(noreturn)) }
}
