//! Read-only boot archive, optional FAT32 volume and shared volatile /tmp.
//! Handles keep stable node indices. Only closed RAM nodes can be recycled.

use crate::volume;
use alloc::{string::String, vec, vec::Vec};
use naming::shared_types::{FileType, OpenOptions, RawDirent, SeekOrigin};
use spin::Mutex;
use syscall::return_vals::{Errno, SyscallResult};
use tar_no_std::TarArchiveRef;

const ROOT: usize = 0;
// Limit RAM files to 256 KiB of payload on the 1 MiB kernel heap.
const MAX_RAM_NODES: usize = 64;
const MAX_FILE: usize = 4096;

enum Data {
    Directory,
    Archive(&'static [u8]),
    Ram(Vec<u8>),
}

impl Data {
    fn bytes(&self) -> Result<&[u8], Errno> {
        match self {
            Self::Archive(data) => Ok(data),
            Self::Ram(data) => Ok(data),
            Self::Directory => Err(Errno::EISDIR),
        }
    }
}

struct Node {
    parent: usize,
    name: String,
    data: Data,
    opens: usize,
}

impl Node {
    fn new(parent: usize, name: &str, data: Data) -> Self {
        Self {
            parent,
            name: name.into(),
            data,
            opens: 0,
        }
    }
}

struct Tree {
    nodes: Vec<Option<Node>>,
    tmp: usize,
    has_archive: bool,
}

static TREE: spin::Once<Mutex<Tree>> = spin::Once::new();

fn tree() -> spin::MutexGuard<'static, Tree> {
    TREE.get().expect("VFS not mounted").lock()
}

pub fn mount(archive: Option<TarArchiveRef<'static>>, sd: bool) -> bool {
    let mut fs = Tree {
        nodes: vec![Some(Node::new(usize::MAX, "", Data::Directory))],
        tmp: 0,
        has_archive: false,
    };
    fs.has_archive = archive.is_some_and(|archive| fs.index(archive).is_ok());
    if !fs.has_archive {
        fs.nodes.truncate(1);
    }
    if volume::mount_usb() {
        fs.nodes.push(Some(Node::new(ROOT, "usb", Data::Directory)));
    }
    if sd {
        fs.nodes.push(Some(Node::new(ROOT, "sd", Data::Directory)));
    }
    fs.tmp = fs.nodes.len();
    fs.nodes.push(Some(Node::new(ROOT, "tmp", Data::Directory)));
    let mounted = fs.has_archive;
    TREE.call_once(|| Mutex::new(fs));
    mounted
}

impl Tree {
    fn node(&self, index: usize) -> &Node {
        self.nodes[index].as_ref().unwrap()
    }

    fn node_mut(&mut self, index: usize) -> &mut Node {
        self.nodes[index].as_mut().unwrap()
    }

    fn child(&self, parent: usize, name: &str) -> Option<usize> {
        self.nodes
            .iter()
            .position(|slot| slot.as_ref().is_some_and(|node| node.parent == parent && node.name == name))
    }

    fn index(&mut self, archive: TarArchiveRef<'static>) -> Result<(), Errno> {
        for entry in archive.entries() {
            if !entry.posix_header().typeflag.try_to_type_flag().is_ok_and(|flag| flag.is_regular_file()) {
                continue;
            }
            let filename = entry.filename();
            let path = filename.as_str().map_err(|_| Errno::EBADSTR)?;
            if path == "usb" || path.starts_with("usb/") || path == "tmp" || path.starts_with("tmp/") || path == "sd" || path.starts_with("sd/") {
                continue;
            }
            let mut parts = path.split('/').peekable();
            let mut parent = ROOT;
            while let Some(name) = parts.next() {
                if matches!(name, "" | "." | "..") || name.len() >= 256 {
                    return Err(Errno::EINVAL);
                }
                let file = parts.peek().is_none();
                if let Some(index) = self.child(parent, name) {
                    if file || !matches!(self.node(index).data, Data::Directory) {
                        return Err(Errno::EEXIST);
                    }
                    parent = index;
                } else {
                    if self.nodes.len() == 1024 {
                        return Err(Errno::ENOMEM);
                    }
                    let data = if file { Data::Archive(entry.data()) } else { Data::Directory };
                    self.nodes.push(Some(Node::new(parent, name, data)));
                    parent = self.nodes.len() - 1;
                }
            }
        }
        Ok(())
    }

    fn lookup(&self, path: &str) -> SyscallResult {
        if path.is_empty() {
            return Err(Errno::ENOENT);
        }
        let mut index = ROOT;
        for name in path.split('/') {
            if !matches!(self.node(index).data, Data::Directory) {
                return Err(Errno::ENOTDIR);
            }
            match name {
                "" | "." => continue,
                ".." => return Err(Errno::EINVAL),
                _ => {}
            }
            index = self.child(index, name).ok_or(if self.has_archive || index != ROOT {
                Errno::ENOENT
            } else {
                Errno::ENOHANDLES
            })?;
        }
        Ok(index)
    }

    fn create(&mut self, path: &str, directory: bool) -> SyscallResult {
        let path = if directory { path.trim_end_matches('/') } else { path };
        let (prefix, name) = path.rsplit_once('/').unwrap_or(("", path));
        if matches!(name, "" | "." | "..") {
            return Err(Errno::EINVAL);
        }
        let parent = if prefix.is_empty() { ROOT } else { self.lookup(prefix)? };
        if parent < self.tmp {
            return Err(Errno::ERDONLY);
        }
        if !matches!(self.node(parent).data, Data::Directory) {
            return Err(Errno::ENOTDIR);
        }
        if self.child(parent, name).is_some() {
            return Err(Errno::EEXIST);
        }
        let start = self.tmp + 1;
        let index = self.nodes[start..].iter().position(Option::is_none).map_or(self.nodes.len(), |i| start + i);
        if index - start >= MAX_RAM_NODES {
            return Err(Errno::ENOMEM);
        }
        let data = if directory { Data::Directory } else { Data::Ram(Vec::new()) };
        let node = Some(Node::new(parent, name, data));
        if index == self.nodes.len() {
            self.nodes.push(node);
        } else {
            self.nodes[index] = node;
        }
        Ok(index)
    }
}

pub fn binary(name: &str) -> Result<&'static [u8], Errno> {
    let fs = tree();
    let index = fs.child(fs.lookup("/bin")?, name).ok_or(Errno::ENOENT)?;
    match fs.node(index).data {
        Data::Archive(data) => Ok(data),
        _ => Err(Errno::EISDIR),
    }
}

pub fn create(path: &str, directory: bool) -> SyscallResult {
    if let Some(name) = volume::path(path)? {
        return volume::create(&name, directory);
    }
    let mut fs = tree();
    if !directory && let Ok(index) = fs.lookup(path) {
        if index < fs.tmp {
            return Err(Errno::ERDONLY);
        }
        fs.node(index).data.bytes()?;
        return Ok(0);
    }
    fs.create(path, directory).map(|_| 0)
}

pub fn remove(path: &str) -> SyscallResult {
    if path.trim_end_matches('/').rsplit('/').next() == Some(".") {
        return Err(Errno::EINVAL);
    }
    if let Some(name) = volume::path(path)? {
        // FAT has short-name aliases. Do not unlink while a descriptor
        // could still refer to the same entry through a different path.
        let fs = tree();
        if fs.node(fs.lookup(name.root)?).opens != 0 {
            return Err(Errno::EBUSY);
        }
        return volume::remove(&name);
    }
    let mut fs = tree();
    let index = fs.lookup(path)?;
    if index <= fs.tmp {
        return Err(Errno::ERDONLY);
    }
    if fs.node(index).opens != 0 {
        return Err(Errno::EBUSY);
    }
    if fs.nodes.iter().flatten().any(|node| node.parent == index) {
        return Err(Errno::ENOTEMPTY);
    }
    fs.nodes[index] = None;
    Ok(0)
}

struct Handle {
    volume_path: Option<volume::Path>,
    index: usize,
    offset: usize,
    flags: OpenOptions,
}

impl Drop for Handle {
    fn drop(&mut self) {
        tree().node_mut(self.index).opens -= 1;
    }
}

#[derive(Default)]
pub struct Files([Option<Handle>; 8]);

impl Files {
    pub fn open(&mut self, path: &str, bits: usize) -> SyscallResult {
        let flags = OpenOptions::from_bits(bits).ok_or(Errno::EINVAL)?;
        let writable = flags.intersects(OpenOptions::READWRITE | OpenOptions::WRITEONLY);
        let directory = flags.contains(OpenOptions::DIRECTORY);
        let create = flags.contains(OpenOptions::CREATE);
        let access = flags & (OpenOptions::READONLY | OpenOptions::READWRITE | OpenOptions::WRITEONLY);
        if (!directory && access.bits().count_ones() != 1)
            || (flags.contains(OpenOptions::EXCLUSIVE) && !create)
            || (flags.contains(OpenOptions::TRUNCATE) && !writable)
            || (directory && (create || writable))
        {
            return Err(Errno::EINVAL);
        }
        let fd = self.0.iter().position(Option::is_none).ok_or(Errno::ENOHANDLES)?;
        let mut fs = tree();
        if let Some(name) = volume::path(path)? {
            let index = fs.lookup(name.root)?;
            volume::open(&name, flags)?;
            fs.node_mut(index).opens += 1;
            self.0[fd] = Some(Handle {
                index,
                volume_path: Some(name),
                offset: 0,
                flags,
            });
            return Ok(fd);
        }
        let index = match fs.lookup(path) {
            Ok(_) if flags.contains(OpenOptions::EXCLUSIVE) => return Err(Errno::EEXIST),
            Ok(index) => index,
            Err(Errno::ENOENT) if create => fs.create(path, false)?,
            Err(error) => return Err(error),
        };
        if index < fs.tmp && (writable || create) {
            return Err(Errno::ERDONLY);
        }
        let node = fs.node_mut(index);
        match (directory, &mut node.data) {
            (true, Data::Directory) => {}
            (true, _) => return Err(Errno::ENOTDIR),
            (false, Data::Directory) => return Err(Errno::EISDIR),
            (false, Data::Ram(data)) if flags.contains(OpenOptions::TRUNCATE) => data.clear(),
            _ => {}
        }
        node.opens += 1;
        self.0[fd] = Some(Handle {
            index,
            volume_path: None,
            offset: 0,
            flags,
        });
        Ok(fd)
    }

    fn handle(&mut self, fd: usize) -> Result<&mut Handle, Errno> {
        self.0.get_mut(fd).and_then(Option::as_mut).ok_or(Errno::EBADF)
    }

    pub fn read(&mut self, fd: usize, output: &mut [u8]) -> SyscallResult {
        let handle = self.handle(fd)?;
        if handle.flags.contains(OpenOptions::WRITEONLY) {
            return Err(Errno::EBADF);
        }
        if let Some(path) = &handle.volume_path {
            if handle.flags.contains(OpenOptions::DIRECTORY) {
                return Err(Errno::EISDIR);
            }
            let count = volume::read(path, handle.offset, output)?;
            handle.offset += count;
            return Ok(count);
        }
        let fs = tree();
        let data = fs.node(handle.index).data.bytes()?;
        let remaining = data.get(handle.offset..).unwrap_or_default();
        let count = output.len().min(remaining.len());
        output[..count].copy_from_slice(&remaining[..count]);
        handle.offset += count;
        Ok(count)
    }

    pub fn write(&mut self, fd: usize, input: &[u8]) -> SyscallResult {
        let handle = self.handle(fd)?;
        if let Some(path) = &handle.volume_path {
            if !handle.flags.intersects(OpenOptions::READWRITE | OpenOptions::WRITEONLY) {
                return Err(Errno::EBADF);
            }
            let count = volume::write(path, handle.offset, input)?;
            handle.offset += count;
            return Ok(count);
        }
        let mut fs = tree();
        let data = match &mut fs.node_mut(handle.index).data {
            Data::Directory => return Err(Errno::EISDIR),
            Data::Archive(_) => return Err(Errno::ERDONLY),
            Data::Ram(data) => data,
        };
        if !handle.flags.intersects(OpenOptions::READWRITE | OpenOptions::WRITEONLY) {
            return Err(Errno::EBADF);
        }
        let end = handle.offset.checked_add(input.len()).filter(|&n| n <= MAX_FILE).ok_or(Errno::ENOMEM)?;
        if end > data.len() {
            data.try_reserve_exact(end - data.len()).map_err(|_| Errno::ENOMEM)?;
            data.resize(end, 0);
        }
        data[handle.offset..end].copy_from_slice(input);
        handle.offset = end;
        Ok(input.len())
    }

    pub fn seek(&mut self, fd: usize, offset: isize, origin: usize) -> SyscallResult {
        let handle = self.handle(fd)?;
        let len = if let Some(path) = &handle.volume_path {
            if handle.flags.contains(OpenOptions::DIRECTORY) {
                return Err(Errno::EISDIR);
            }
            volume::size(path)?
        } else {
            tree().node(handle.index).data.bytes()?.len()
        };
        let base = match origin {
            n if n == SeekOrigin::Start as usize => 0,
            n if n == SeekOrigin::Current as usize => handle.offset,
            n if n == SeekOrigin::End as usize => len,
            _ => return Err(Errno::EINVAL),
        };
        handle.offset = base.checked_add_signed(offset).filter(|&n| n <= isize::MAX as usize).ok_or(Errno::EINVAL)?;
        Ok(handle.offset)
    }

    pub fn readdir(&mut self, fd: usize) -> Result<Option<RawDirent>, Errno> {
        let handle = self.handle(fd)?;
        if let Some(path) = &handle.volume_path {
            if !handle.flags.contains(OpenOptions::DIRECTORY) {
                return Err(Errno::ENOTDIR);
            }
            let entry = volume::readdir(path, handle.offset)?;
            handle.offset += usize::from(entry.is_some());
            return Ok(entry);
        }
        let fs = tree();
        if !matches!(fs.node(handle.index).data, Data::Directory) {
            return Err(Errno::ENOTDIR);
        }
        while let Some(slot) = fs.nodes.get(handle.offset) {
            handle.offset += 1;
            if let Some(node) = slot
                && node.parent == handle.index
            {
                let mut entry = RawDirent::new();
                entry.d_type = if matches!(node.data, Data::Directory) {
                    FileType::Directory
                } else {
                    FileType::Regular
                } as usize;
                entry.d_name[..node.name.len()].copy_from_slice(node.name.as_bytes());
                return Ok(Some(entry));
            }
        }
        Ok(None)
    }

    pub fn close(&mut self, fd: usize) -> SyscallResult {
        self.0.get_mut(fd).and_then(Option::take).ok_or(Errno::EBADF)?;
        Ok(0)
    }
}
