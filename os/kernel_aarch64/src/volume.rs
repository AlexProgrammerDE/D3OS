//! FAT32 data volume. Finish each operation with a clean FAT and FSInfo
//! sector so an idle console can be powered off without a shutdown syscall.

use crate::sd::{Disk, Host, Partition};
use alloc::string::String;
use fatfs::{Error, FatType, FileSystem, FsOptions, Read, Seek, SeekFrom, Write};
use naming::shared_types::{FileType, OpenOptions, RawDirent};
use syscall::return_vals::{Errno, SyscallResult};

static PARTITION: spin::Once<Partition> = spin::Once::new();

fn filesystem(partition: Partition) -> Result<FileSystem<Disk>, Errno> {
    let disk = Disk::new(partition);
    let fs = FileSystem::new(disk, FsOptions::new()).map_err(error)?;
    if fs.fat_type() != FatType::Fat32 {
        return Err(Errno::EINVAL);
    }
    Ok(fs)
}

pub fn mount(host: Host) -> Option<u32> {
    let partition = Partition::discover(host).ok()?;
    filesystem(partition).ok()?.unmount().ok()?;
    PARTITION.call_once(|| partition);
    Some(partition.start)
}

fn error(e: Error<()>) -> Errno {
    match e {
        Error::NotFound => Errno::ENOENT,
        Error::AlreadyExists => Errno::EEXIST,
        Error::DirectoryIsNotEmpty => Errno::ENOTEMPTY,
        Error::NotEnoughSpace => Errno::ENOMEM,
        Error::InvalidInput | Error::InvalidFileNameLength | Error::UnsupportedFileNameCharacter => Errno::EINVAL,
        _ => Errno::EUNKN,
    }
}

fn access<T>(op: impl FnOnce(&FileSystem<Disk>) -> Result<T, Error<()>>) -> Result<T, Errno> {
    let fs = filesystem(*PARTITION.get().ok_or(Errno::ENOENT)?)?;
    let result = op(&fs);
    fs.unmount().map_err(error)?;
    result.map_err(error)
}

pub fn path(path: &str) -> Result<Option<String>, Errno> {
    let mut parts = path.split('/').filter(|s| !matches!(*s, "" | "."));
    if parts.next() != Some("sd") {
        return Ok(None);
    }
    if PARTITION.get().is_none() {
        return Err(Errno::ENOENT);
    }
    let mut relative = String::new();
    for (depth, name) in parts.enumerate() {
        // The FAT library walks directories recursively on the kernel stack.
        if depth >= 4 || name == ".." || !name.is_ascii() || name.ends_with(['.', ' ']) {
            return Err(Errno::EINVAL);
        }
        if !relative.is_empty() {
            relative.push('/');
        }
        relative.push_str(name);
    }
    Ok(Some(relative))
}

pub fn create(path: &str, directory: bool) -> SyscallResult {
    if path.is_empty() {
        return Err(Errno::EEXIST);
    }
    access(|fs| {
        let root = fs.root_dir();
        if directory {
            if root.open_dir(path).is_ok() {
                return Err(Error::AlreadyExists);
            }
            root.create_dir(path)?;
        } else {
            root.create_file(path)?.flush()?;
        }
        Ok(0)
    })
}

pub fn remove(path: &str) -> SyscallResult {
    if path.is_empty() {
        return Err(Errno::EBUSY);
    }
    access(|fs| fs.root_dir().remove(path).map(|_| 0))
}

pub fn open(path: &str, flags: OpenOptions) -> Result<(), Errno> {
    if path.is_empty() && !flags.contains(OpenOptions::DIRECTORY) {
        return Err(Errno::EISDIR);
    }
    access(|fs| {
        let root = fs.root_dir();
        if flags.contains(OpenOptions::DIRECTORY) {
            if !path.is_empty() {
                root.open_dir(path)?;
            }
        } else {
            let mut file = if flags.contains(OpenOptions::CREATE) {
                if flags.contains(OpenOptions::EXCLUSIVE) && root.open_file(path).is_ok() {
                    return Err(Error::AlreadyExists);
                }
                root.create_file(path)?
            } else {
                root.open_file(path)?
            };
            if flags.contains(OpenOptions::TRUNCATE) {
                file.truncate()?;
                file.flush()?;
            }
        }
        Ok(())
    })
}

pub fn read(path: &str, pos: usize, output: &mut [u8]) -> SyscallResult {
    access(|fs| {
        let mut file = fs.root_dir().open_file(path)?;
        file.seek(SeekFrom::Start(pos as u64))?;
        file.read(output)
    })
}

pub fn write(path: &str, pos: usize, input: &[u8]) -> SyscallResult {
    access(|fs| {
        let mut file = fs.root_dir().open_file(path)?;
        if file.seek(SeekFrom::Start(pos as u64))? != pos as u64 {
            return Err(Error::InvalidInput);
        }
        file.write_all(input)?;
        file.flush()?;
        Ok(input.len())
    })
}

pub fn size(path: &str) -> SyscallResult {
    access(|fs| Ok(fs.root_dir().open_file(path)?.size().ok_or(Error::InvalidInput)? as usize))
}

pub fn readdir(path: &str, offset: usize) -> Result<Option<RawDirent>, Errno> {
    access(|fs| {
        let root = fs.root_dir();
        let dir = if path.is_empty() { root } else { root.open_dir(path)? };
        let mut skip = offset;
        for entry in dir.iter() {
            let entry = entry?;
            let name = entry.file_name();
            if matches!(name.as_str(), "." | "..") {
                continue;
            }
            if skip > 0 {
                skip -= 1;
                continue;
            }
            let mut result = RawDirent::new();
            if name.len() >= result.d_name.len() {
                return Err(Error::InvalidFileNameLength);
            }
            result.d_name[..name.len()].copy_from_slice(name.as_bytes());
            result.d_type = if entry.is_dir() { FileType::Directory } else { FileType::Regular } as usize;
            return Ok(Some(result));
        }
        Ok(None)
    })
}
