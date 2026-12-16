//! BCM2711 GENET with a dedicated uncached descriptor buffer pool.
use alloc::string::String;
use bcm2711_hal::{
    ethernet::{DMA_BYTES, Genet, MacAddr},
    mailbox, pac,
};
use core::fmt::Write;
use spin::Mutex;

#[repr(align(4096))]
struct Pool([u8; DMA_BYTES]);
#[unsafe(link_section = ".dma")]
static mut POOL: Pool = Pool([0; DMA_BYTES]);

struct Network {
    eth: Genet,
    mac: MacAddr,
}

// DMA addresses refer to POOL for the lifetime of the kernel. Only core 0
// accesses the driver, serialized by the network lock.
unsafe impl Send for Network {}
static NET: Mutex<Option<Network>> = Mutex::new(None);

pub fn init() {
    let Ok(mac) = mailbox::board_mac() else { return };
    if mac.0 == [0; 6] || mac.0[0] & 1 != 0 {
        return;
    }
    // Called once after the non-cacheable DMA block and GENET registers are mapped.
    let Ok(eth) = (unsafe { Genet::new(pac::GENET::steal(), mac, (&raw mut POOL.0).cast()) }) else {
        return;
    };
    *NET.lock() = Some(Network { eth, mac });
}

pub fn status() -> String {
    let mut lock = NET.lock();
    let Some(net) = lock.as_mut() else { return "GENET unavailable\n".into() };
    let mut text = String::new();
    let _ = writeln!(text, "GENET {} PHY {}", net.mac, net.eth.phy_address());
    if let Some(link) = net.eth.poll_link() {
        let _ = writeln!(text, "Link: {link}");
    } else {
        text.push_str("Link down\n");
    }
    text
}
