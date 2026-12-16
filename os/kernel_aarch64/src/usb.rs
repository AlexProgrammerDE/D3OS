//! Polled VL805 host on the Pi 4B PCIe bus.

use alloc::string::String;
use bcm2711_hal::{
    pac, pcie,
    xhci::{Device, Xhci},
};
use core::fmt::Write;
use spin::Mutex;

struct Bus {
    host: Xhci,
    devices: [Option<Device>; 8],
}

// The controller owns its static DMA area. All access goes through BUS on core 0.
unsafe impl Send for Bus {}
static BUS: Mutex<Option<Bus>> = Mutex::new(None);

pub fn init() -> Result<(), &'static str> {
    // Only the boot CPU takes this peripheral, once, after mapping both windows.
    let mut pci = pcie::Pcie::new(unsafe { pac::PCIE::steal() }, Default::default()).map_err(|_| "PCIe link down")?;
    let mut functions = [None; 8];
    let count = pci.enumerate(&mut functions).map_err(|_| "PCIe enumeration failed")?;
    let controller = functions[..count]
        .iter()
        .flatten()
        .find(|f| f.class == pcie::PCI_CLASS_SERIAL_USB_XHCI)
        .ok_or("no xHCI function")?;
    let mut host = Xhci::from_pcie(&pci, controller).map_err(|_| "xHCI initialization failed")?;
    let mut devices = [const { None }; 8];
    host.attach_all(&mut devices).map_err(|_| "USB enumeration failed")?;
    *BUS.lock() = Some(Bus { host, devices });
    Ok(())
}

pub fn status() -> String {
    let bus = BUS.lock();
    let Some(bus) = bus.as_ref() else { return "xHCI unavailable\n".into() };
    let mut output = String::new();
    let _ = writeln!(output, "xHCI: {} ports", bus.host.num_ports());
    for dev in bus.devices.iter().flatten() {
        let d = dev.device_descriptor();
        let _ = writeln!(output, "Slot {} {:04x}:{:04x} {:?}", dev.slot(), d.vendor_id, d.product_id, dev.speed());
    }
    output
}
