//! Discover RAM before enabling translation. Only map whole, unreserved
//! 2 MiB blocks covered by the first GiB of the boot page tables.

use fdt::Fdt;

pub const PAGE: usize = 4096;
pub const BLOCK: usize = 512 * PAGE;
pub const BLOCKS: usize = 512;

pub struct MemoryMap {
    pub checkip: bool,
    pub pi4b: bool,
    pub spin_table: bool,
    pub pcie: bool,
    pub genet: bool,
    pub sd_host: Option<crate::sd::Host>,
    pub source: &'static str,
    pub ram_bytes: usize,
    usable: [bool; BLOCKS],
    pub initrd: Option<core::ops::Range<usize>>,
}

// fdt 0.1.5 cannot skip FDT_NOP tokens between siblings or properties.
// Compact only the structure block. String and reservation offsets stay fixed.
fn compact_fdt(blob: &mut [u8]) {
    let word = |data: &[u8], offset| u32::from_be_bytes(data[offset..offset + 4].try_into().unwrap()) as usize;
    let offset = word(blob, 8);
    let len = word(blob, 36);
    let data = &mut blob[offset..offset + len];
    let mut read = 0;
    let mut write = 0;
    loop {
        let start = read;
        let token = word(data, read);
        read += 4;
        match token {
            1 => {
                let name = data[read..].iter().position(|&b| b == 0).expect("Invalid node name");
                read += (name + 1).next_multiple_of(4);
            }
            2 | 9 => {}
            3 => read += 8 + word(data, read).next_multiple_of(4),
            4 => continue,
            _ => panic!("Invalid FDT token"),
        }
        if write != start {
            data.copy_within(start..read, write);
        }
        write += read - start;
        if token == 9 {
            break;
        }
    }
    blob[36..40].copy_from_slice(&(write as u32).to_be_bytes());
}

pub const DMA: usize = 0x0200_0000;

fn enabled(tree: &Fdt<'_>, compatible: &str) -> bool {
    tree.all_nodes().any(|node| {
        node.compatible().is_some_and(|ids| ids.all().any(|id| id == compatible))
            && matches!(node.property("status").and_then(|p| p.as_str()), None | Some("okay" | "ok"))
    })
}

impl MemoryMap {
    /// # Safety
    /// The firmware must supply an exclusively owned FDT in writable RAM or a terminated ATAG list
    /// at this physical address. Call before enabling the MMU.
    pub unsafe fn read(addr: usize) -> Self {
        assert!(addr != 0 && addr.is_multiple_of(4), "Missing or misaligned boot data");
        let mut map = Self {
            checkip: false,
            pi4b: false,
            spin_table: true, // QEMU ATAG boot uses the Pi spin table.
            pcie: false,
            genet: false,
            sd_host: Some(crate::sd::Host::Legacy),
            source: "ATAG",
            ram_bytes: 0,
            usable: [false; BLOCKS],
            initrd: None,
        };
        let ptr = addr as *const u32;
        if unsafe { ptr.read() } == 0xd00dfeed_u32.to_be() {
            let size = u32::from_be(unsafe { ptr.add(1).read() }) as usize;
            assert!((40..=BLOCK).contains(&size), "Invalid device tree size");
            let bytes = unsafe { core::slice::from_raw_parts_mut(addr as *mut u8, size) };
            compact_fdt(bytes);
            map.source = "FDT";
            map.read_fdt(Fdt::new(bytes).expect("Invalid device tree"));
            map.reserve(addr, size);
        } else {
            // QEMU supplies ATAG_CORE, ATAG_MEM and ATAG_NONE without -dtb.
            assert_eq!(unsafe { ptr.add(1).read() }, 0x5441_0001, "Unknown boot data");
            let mut offset = 0;
            loop {
                assert!(offset + 2 <= PAGE / 4, "Unterminated ATAG list");
                let tag = unsafe { ptr.add(offset) };
                let words = unsafe { tag.read() } as usize;
                let kind = unsafe { tag.add(1).read() };
                if kind == 0 {
                    break;
                }
                assert!(words >= 2 && offset + words <= PAGE / 4, "Invalid ATAG length");
                if kind == 0x5441_0009 {
                    let args = unsafe { core::slice::from_raw_parts(tag.add(2).cast::<u8>(), (words - 2) * 4) };
                    map.checkip = args.split(|&b| b == 0).next() == Some(b"d3os.checkip");
                }
                if kind == 0x5441_0002 {
                    assert_eq!(words, 4);
                    map.add_ram(unsafe { tag.add(3).read() } as usize, unsafe { tag.add(2).read() } as usize);
                }
                if kind == 0x5442_0005 {
                    assert_eq!(words, 4);
                    let start = unsafe { tag.add(2).read() } as usize;
                    let size = unsafe { tag.add(3).read() } as usize;
                    map.initrd = Some(start..start + size);
                }
                offset += words;
            }
            map.reserve(addr, (offset + 2) * 4);
        }
        if let Some(range) = map.initrd.clone() {
            assert!(range.start >= BLOCK && range.end <= BLOCKS * BLOCK && !range.is_empty(), "Invalid initrd range");
            map.reserve(range.start, range.len());
        }
        if map.pcie || map.genet {
            map.pcie &= map.usable[DMA / BLOCK];
            map.genet &= map.usable[DMA / BLOCK];
            map.reserve(DMA, BLOCK);
        }
        // The linker keeps the image, tables and boot stack in block zero.
        map.usable[0] = false;
        assert!(map.blocks().next().is_some(), "No usable low RAM");
        map
    }

    fn read_fdt(&mut self, tree: Fdt<'_>) {
        self.sd_host = crate::sd::Host::from_tree(&tree);
        let root = tree.find_node("/").expect("Missing root");
        self.pi4b = root.compatible().is_some_and(|ids| ids.all().any(|id| id == "raspberrypi,4-model-b"));
        self.spin_table = self.pi4b
            && [0xe0, 0xe8, 0xf0].iter().all(|addr| {
                tree.all_nodes().any(|node| {
                    node.property("enable-method").and_then(|p| p.as_str()) == Some("spin-table")
                        && node.property("cpu-release-addr").and_then(|p| p.as_usize()) == Some(*addr)
                })
            });
        self.genet = self.pi4b && enabled(&tree, "brcm,bcm2711-genet-v5");
        self.pcie = self.pi4b && enabled(&tree, "brcm,bcm2711-pcie");
        for node in root.children() {
            if node.name.split('@').next() == Some("memory") && node.property("status").and_then(|p| p.as_str()) != Some("disabled") {
                for region in node.reg().expect("Missing memory reg") {
                    self.add_ram(region.starting_address as usize, region.size.expect("Missing memory size"));
                }
            }
        }
        for region in tree.memory_reservations() {
            self.reserve(region.address() as usize, region.size());
        }
        if let Some(reserved) = root.children().find(|node| node.name == "reserved-memory") {
            for node in reserved.children() {
                for region in node.reg().into_iter().flatten() {
                    self.reserve(region.starting_address as usize, region.size.expect("Missing reservation size"));
                }
            }
        }
        if let Some(chosen) = root.children().find(|node| node.name == "chosen")
            && let Some(start) = chosen.property("linux,initrd-start").and_then(|p| p.as_usize())
        {
            let end = chosen.property("linux,initrd-end").and_then(|p| p.as_usize()).expect("Missing initrd end");
            self.initrd = Some(start..end);
        }
    }

    fn add_ram(&mut self, start: usize, size: usize) {
        self.ram_bytes = self.ram_bytes.checked_add(size).expect("Invalid RAM size");
        let end = start.checked_add(size).expect("Invalid RAM range");
        let first = start.div_ceil(BLOCK).min(BLOCKS);
        let last = (end / BLOCK).min(BLOCKS);
        if first < last {
            self.usable[first..last].fill(true);
        }
    }

    fn reserve(&mut self, start: usize, size: usize) {
        let end = start.checked_add(size).expect("Invalid reservation");
        if size != 0 {
            self.usable[(start / BLOCK).min(BLOCKS)..end.div_ceil(BLOCK).min(BLOCKS)].fill(false);
        }
    }

    pub fn blocks(&self) -> impl Iterator<Item = usize> + '_ {
        (0..BLOCKS).filter(|&i| self.usable[i])
    }
}
