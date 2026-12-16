//! Shared output, file commands and entry points for the Pi user programs.
#![no_std]

use core::fmt::{self, Write};
use naming::shared_types::{FileType, OpenOptions, RawDirent, SeekOrigin};
use syscall::{
    SystemCall::{self, *},
    return_vals::Errno,
    syscall,
};

pub struct Console;

impl Console {
    pub fn write_bytes(&mut self, bytes: &[u8]) -> Result<(), Errno> {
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

pub fn report(uart: &mut Console, call: SystemCall) {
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

pub fn file_command(uart: &mut Console, command: &str, args: &str) -> Result<(), Errno> {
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

pub fn file_error(uart: &mut Console, path: &str, error: Errno) {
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

#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    unsafe { core::arch::asm!("brk #0", options(noreturn)) }
}

pub fn utility(name: &str) -> ! {
    let mut buffer = [0u8; 128];
    let len = syscall(ReceiveMessage, &[buffer.as_mut_ptr() as usize, buffer.len()]).unwrap();
    let args = core::str::from_utf8(&buffer[..len]).unwrap_or("");
    let mut console = Console;
    match name {
        "ps" => report(&mut console, ProcessStatus),
        "ip" => report(&mut console, GetIpAddresses),
        "about" => {
            let _ = writeln!(console, "D3OS for Raspberry Pi 4B (aarch64)");
            report(&mut console, BoardStatus);
            let _ = writeln!(console, "Processes: {}", syscall(ProcessCount, &[]).unwrap());
        }
        "ls" | "cat" => {
            let path = if name == "ls" && args.is_empty() { "/" } else { args };
            if let Err(error) = file_command(&mut console, name, path) {
                file_error(&mut console, path, error);
            }
        }
        _ => unreachable!(),
    }
    syscall(ProcessExit, &[]).unwrap();
    unreachable!()
}
