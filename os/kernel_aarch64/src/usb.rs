//! Polled VL805 host on the Pi 4B PCIe bus.

use alloc::string::String;
use bcm2711_hal::{
    pac, pcie,
    xhci::{Device, Xhci},
};
use core::fmt::Write;
use spin::Mutex;

use crate::hid::{Keyboard, Mouse};
use alloc::collections::VecDeque;
use bcm2711_hal::{
    arch_timer::Duration,
    usb_host::{Descriptor, EndpointDescriptor, EndpointType, SetupPacket},
};

struct Input {
    device: usize,
    ep: EndpointDescriptor,
    keyboard: Option<Keyboard>,
}

use bcm2711_hal::xhci::msd::MassStorage;
struct Storage {
    index: usize,
    disk: MassStorage,
    sectors: u64,
}
struct Bus {
    storage: Option<Storage>,
    inputs: alloc::vec::Vec<Input>,
    keys: VecDeque<u8>,
    mouse: Mouse,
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
    let mut inputs = alloc::vec::Vec::new();
    for (device, dev) in devices.iter().enumerate().filter_map(|(i, d)| Some((i, d.as_ref()?))) {
        let mut interface = None;
        for desc in dev.descriptors() {
            match desc {
                Descriptor::Interface(i) => interface = (i.alternate == 0 && i.class == 3 && i.subclass == 1 && matches!(i.protocol, 1 | 2)).then_some(i),
                Descriptor::Endpoint(ep) if ep.is_in() && ep.kind == EndpointType::Interrupt => {
                    let Some(i) = interface.take() else { continue };
                    let setup = SetupPacket {
                        request_type: 0x21,
                        request: 11,
                        value: 0,
                        index: i.number.into(),
                        length: 0,
                    };
                    if host.control_out(dev, setup, &[], Duration::millis(100)).is_ok() {
                        inputs.push(Input {
                            device,
                            ep,
                            keyboard: (i.protocol == 1).then(Keyboard::default),
                        });
                    }
                }
                _ => {}
            }
        }
    }
    let storage = devices.iter().enumerate().find_map(|(index, device)| {
        let dev = device.as_ref()?;
        let mut disk = MassStorage::find(dev)?;
        let _ = disk.test_unit_ready(&mut host, dev);
        let (last, size) = disk.read_capacity(&mut host, dev).ok()?;
        (size == 512 && last != u32::MAX).then_some(Storage {
            index,
            disk,
            sectors: u64::from(last) + 1,
        })
    });
    *BUS.lock() = Some(Bus {
        storage,
        host,
        devices,
        inputs,
        keys: VecDeque::new(),
        mouse: Mouse::default(),
    });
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
    if bus.inputs.iter().any(|i| i.keyboard.is_none()) {
        let _ = writeln!(output, "Mouse: {} {} buttons {}", bus.mouse.x, bus.mouse.y, bus.mouse.buttons);
    }
    output
}

pub fn capacity() -> Option<u64> {
    Some(BUS.lock().as_ref()?.storage.as_ref()?.sectors)
}

pub fn transfer(lba: u32, buffer: &mut [u8; 512], store: bool) -> Result<(), ()> {
    let mut lock = BUS.lock();
    let bus = lock.as_mut().ok_or(())?;
    let storage = bus.storage.as_mut().ok_or(())?;
    if u64::from(lba) >= storage.sectors {
        return Err(());
    }
    let dev = bus.devices[storage.index].as_ref().ok_or(())?;
    if store {
        storage.disk.write_blocks(&mut bus.host, dev, lba, 512, buffer)
    } else {
        storage.disk.read_blocks(&mut bus.host, dev, lba, 512, buffer)
    }
    .map_err(|_| ())
}

pub fn pointer() -> Option<(i32, i32, u8)> {
    let lock = BUS.lock();
    let mouse = &lock.as_ref()?.mouse;
    Some((mouse.x, mouse.y, mouse.buttons))
}

pub fn input() -> Option<u8> {
    let mut lock = BUS.lock();
    let bus = lock.as_mut()?;
    if !bus.keys.is_empty() {
        return bus.keys.pop_front();
    }
    for input in &mut bus.inputs {
        let dev = bus.devices[input.device].as_ref()?;
        let mut data = [0; 8];
        if let Ok(n) = bus.host.interrupt_in(dev, &input.ep, &mut data, Duration::millis(10)) {
            if let Some(keys) = &mut input.keyboard {
                keys.report(&data[..n], |b| bus.keys.push_back(b));
            } else {
                bus.mouse.report(&data[..n]);
            }
        }
    }
    bus.keys.pop_front()
}
