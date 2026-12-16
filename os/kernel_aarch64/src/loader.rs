//! Load static little-endian AArch64 executables from the boot TAR archive.

use crate::memory::PAGE;
use crate::mmu::{IMAGE_END, USER_CODE};
use alloc::vec::Vec;
use goblin::container::{Container, Ctx, Endian};
use goblin::elf::{Elf, header, program_header as ph};
use tar_no_std::TarArchiveRef;

pub struct Program<'a> {
    pub entry: usize,
    segments: Vec<Segment<'a>>,
}

pub struct Segment<'a> {
    pub address: usize,
    pub size: usize,
    pub data: &'a [u8],
    pub writable: bool,
    pub executable: bool,
}

impl<'a> Program<'a> {
    pub fn load(archive: &TarArchiveRef<'a>, name: &str) -> Result<Self, &'static str> {
        let file = archive
            .entries()
            .find(|f| f.filename().as_str().ok().and_then(|path| path.strip_prefix("bin/")) == Some(name))
            .ok_or("missing executable")?;
        Self::parse(file.data())
    }

    fn parse(bytes: &'a [u8]) -> Result<Self, &'static str> {
        let h = Elf::parse_header(bytes).map_err(|_| "invalid ELF header")?;
        if h.e_ident[header::EI_CLASS] != header::ELFCLASS64
            || h.e_ident[header::EI_DATA] != header::ELFDATA2LSB
            || h.e_machine != header::EM_AARCH64
            || h.e_type != header::ET_EXEC
            || h.e_ehsize != 64
            || h.e_phentsize != 56
            || h.e_phnum > 128
        {
            return Err("unsupported ELF format");
        }

        let table = bytes.get(h.e_phoff as usize..).ok_or("invalid program header offset")?;
        let ctx = Ctx::new(Container::Big, Endian::Little);
        let headers = ph::ProgramHeader::parse(table, 0, h.e_phnum as usize, ctx).map_err(|_| "invalid program headers")?;
        let mut segments = Vec::new();
        let mut end = USER_CODE;
        for p in headers {
            match p.p_type {
                ph::PT_DYNAMIC | ph::PT_INTERP | ph::PT_TLS => return Err("unsupported runtime requirements"),
                ph::PT_LOAD => {}
                _ => continue,
            }
            // PT_LOAD segments must be ordered and occupy disjoint pages.
            let address = p.p_vaddr as usize;
            let size = p.p_memsz as usize;
            if address < end
                || address >= IMAGE_END
                || size > IMAGE_END - address
                || p.p_filesz > p.p_memsz
                || !p.is_read()
                || (p.is_write() && p.is_executable())
                || (p.p_align > 1 && (!p.p_align.is_power_of_two() || p.p_offset % p.p_align != p.p_vaddr % p.p_align))
                || p.p_offset % PAGE as u64 != p.p_vaddr % PAGE as u64
            {
                return Err("invalid load segment");
            }
            if size == 0 {
                continue;
            }
            let data = bytes
                .get(p.p_offset as usize..)
                .and_then(|tail| tail.get(..p.p_filesz as usize))
                .ok_or("truncated load segment")?;
            end = (address + size).next_multiple_of(PAGE);
            segments.push(Segment {
                address,
                size,
                data,
                writable: p.is_write(),
                executable: p.is_executable(),
            });
        }
        let entry = h.e_entry as usize;
        if !entry.is_multiple_of(4)
            || !segments
                .iter()
                .any(|s| s.executable && entry >= s.address && entry <= s.address + s.data.len() - 4)
        {
            return Err("invalid entry point");
        }
        Ok(Self { entry, segments })
    }

    pub fn segments(&self) -> &[Segment<'a>] {
        &self.segments
    }

    pub fn image_pages(&self) -> usize {
        let last = self.segments.last().unwrap();
        (last.address + last.size - USER_CODE).div_ceil(PAGE)
    }
}
