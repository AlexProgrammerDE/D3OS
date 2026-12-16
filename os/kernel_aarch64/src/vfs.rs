//! Read-only initrd. Keep file data in the reserved boot mapping and index
//! directory components once, including directories omitted by the TAR writer.

use alloc::{string::String, vec, vec::Vec};
use naming::shared_types::{FileType, OpenOptions, RawDirent};
use syscall::return_vals::{Errno, SyscallResult};
use tar_no_std::TarArchiveRef;

struct Node {
    parent: usize,
    name: String,
    data: Option<&'static [u8]>,
}

static NODES: spin::Once<Vec<Node>> = spin::Once::new();
const ROOT: usize = 0;

fn child(nodes: &[Node], parent: usize, name: &str) -> Option<usize> {
    nodes.iter().position(|node| node.parent == parent && node.name == name)
}

pub fn mount(archive: TarArchiveRef<'static>) -> Result<(), Errno> {
    let mut nodes = vec![Node {
        parent: usize::MAX,
        name: String::new(),
        data: None,
    }];
    for entry in archive.entries() {
        if !entry.posix_header().typeflag.try_to_type_flag().is_ok_and(|flag| flag.is_regular_file()) {
            continue;
        }
        let filename = entry.filename();
        let path = filename.as_str().map_err(|_| Errno::EBADSTR)?;
        let mut parts = path.split('/').peekable();
        let mut parent = ROOT;
        while let Some(name) = parts.next() {
            if matches!(name, "" | "." | "..") || name.len() >= 256 {
                return Err(Errno::EINVAL);
            }
            let file = parts.peek().is_none();
            if let Some(index) = child(&nodes, parent, name) {
                if file || nodes[index].data.is_some() {
                    return Err(Errno::EEXIST);
                }
                parent = index;
            } else {
                // Bound the index on the 1 MiB kernel heap.
                if nodes.len() == 1024 {
                    return Err(Errno::ENOMEM);
                }
                nodes.push(Node {
                    parent,
                    name: name.into(),
                    data: file.then(|| entry.data()),
                });
                parent = nodes.len() - 1;
            }
        }
    }
    NODES.call_once(|| nodes);
    Ok(())
}

fn nodes() -> Result<&'static [Node], Errno> {
    NODES.get().map(Vec::as_slice).ok_or(Errno::ENOHANDLES)
}

fn lookup(path: &str) -> SyscallResult {
    let nodes = nodes()?;
    if path.is_empty() {
        return Err(Errno::ENOENT);
    }
    let mut index = ROOT;
    for name in path.split('/') {
        if matches!(name, "" | ".") {
            continue;
        }
        if name == ".." {
            return Err(Errno::EINVAL);
        }
        if nodes[index].data.is_some() {
            return Err(Errno::ENOTDIR);
        }
        index = child(nodes, index, name).ok_or(Errno::ENOENT)?;
    }
    if path.ends_with('/') && nodes[index].data.is_some() {
        return Err(Errno::ENOTDIR);
    }
    Ok(index)
}

pub fn binary(name: &str) -> Result<&'static [u8], Errno> {
    let nodes = nodes()?;
    let index = child(nodes, lookup("/bin")?, name).ok_or(Errno::ENOENT)?;
    nodes[index].data.ok_or(Errno::EISDIR)
}

struct Handle {
    index: usize,
    offset: usize,
}

#[derive(Default)]
pub struct Files([Option<Handle>; 8]);

impl Files {
    pub fn open(&mut self, path: &str, bits: usize) -> SyscallResult {
        let flags = OpenOptions::from_bits(bits).ok_or(Errno::EINVAL)?;
        if flags.intersects(OpenOptions::CREATE | OpenOptions::WRITEONLY | OpenOptions::READWRITE) {
            return Err(Errno::ERDONLY);
        }
        if flags.is_empty() || flags.contains(OpenOptions::EXCLUSIVE) {
            return Err(Errno::EINVAL);
        }
        let index = lookup(path)?;
        match (flags.contains(OpenOptions::DIRECTORY), nodes()?[index].data.is_none()) {
            (true, false) => return Err(Errno::ENOTDIR),
            (false, true) => return Err(Errno::EISDIR),
            _ => {}
        }
        let fd = self.0.iter().position(Option::is_none).ok_or(Errno::ENOHANDLES)?;
        self.0[fd] = Some(Handle { index, offset: 0 });
        Ok(fd)
    }

    fn handle(&mut self, fd: usize) -> Result<&mut Handle, Errno> {
        self.0.get_mut(fd).and_then(Option::as_mut).ok_or(Errno::EBADF)
    }

    pub fn read(&mut self, fd: usize, len: usize) -> Result<&'static [u8], Errno> {
        let handle = self.handle(fd)?;
        let data = nodes()?[handle.index].data.ok_or(Errno::EISDIR)?;
        let start = handle.offset;
        handle.offset += len.min(data.len() - start);
        Ok(&data[start..handle.offset])
    }

    pub fn readdir(&mut self, fd: usize) -> Result<Option<RawDirent>, Errno> {
        let handle = self.handle(fd)?;
        let nodes = nodes()?;
        if nodes[handle.index].data.is_some() {
            return Err(Errno::ENOTDIR);
        }
        while let Some(node) = nodes.get(handle.offset) {
            handle.offset += 1;
            if node.parent == handle.index {
                let mut entry = RawDirent::new();
                entry.d_type = if node.data.is_some() { FileType::Regular } else { FileType::Directory } as usize;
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
