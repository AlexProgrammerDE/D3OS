//! BCM2711 GENET with a dedicated uncached descriptor buffer pool.
pub mod checkip;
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

use alloc::vec::Vec;
use smoltcp::{
    iface::{Config, Interface, PollIngressSingleResult, SocketHandle, SocketSet},
    socket::{dhcpv4, dns, tcp},
    time::Instant,
    wire::{DnsQueryType, EthernetAddress, IpAddress, IpCidr},
};
use syscall::return_vals::{Errno, SyscallResult};

struct Network {
    iface: Interface,
    sockets: SocketSet<'static>,
    dhcp: SocketHandle,
    dns: SocketHandle,
    query: Option<dns::QueryHandle>,
    result: String,
    remote: Option<(SocketHandle, Instant)>,
    linked: bool,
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
    let mut eth = eth;
    let mut config = Config::new(EthernetAddress(mac.0).into());
    config.random_seed = bcm2711_hal::arch_timer::now().ticks();
    let iface = Interface::new(config, &mut eth, Instant::from_millis(0));
    let mut sockets = SocketSet::new(Vec::new());
    let dhcp = sockets.add(dhcpv4::Socket::new());
    let dns = sockets.add(dns::Socket::new(&[], Vec::new()));
    *NET.lock() = Some(Network {
        eth,
        mac,
        iface,
        sockets,
        dhcp,
        dns,
        query: None,
        result: String::new(),
        remote: None,
        linked: false,
    });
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
    for address in net.iface.ip_addrs() {
        let _ = writeln!(text, "Address: {address}");
    }
    if net.remote.is_some() {
        text.push_str("Diagnostics on TCP 8023\n");
    }
    text.push_str(&net.result);
    text
}

pub fn resolve(name: &str) -> SyscallResult {
    let mut lock = NET.lock();
    let net = lock.as_mut().ok_or(Errno::ENOTSUP)?;
    if net.query.is_some() || net.iface.ip_addrs().is_empty() {
        return Err(Errno::EBUSY);
    }
    let dns = net.sockets.get_mut::<dns::Socket>(net.dns);
    net.query = Some(dns.start_query(net.iface.context(), name, DnsQueryType::A).map_err(|_| Errno::EINVAL)?);
    net.result = "DNS pending\n".into();
    Ok(0)
}

// Run with IRQs masked during console input. Bound the work per syscall
// so continuous ingress cannot keep the scheduler off the CPU.
pub fn poll() {
    let mut lock = NET.lock();
    let Some(net) = lock.as_mut() else { return };
    let linked = net.eth.poll_link().is_some();
    if linked != net.linked {
        net.linked = linked;
        net.sockets.get_mut::<dhcpv4::Socket>(net.dhcp).reset();
    }
    let now = Instant::from_millis((crate::timer::ticks() * 1000 / crate::timer::HZ) as i64);
    if linked {
        net.iface.poll_maintenance(now);
        for _ in 0..8 {
            if matches!(
                net.iface.poll_ingress_single(now, &mut net.eth, &mut net.sockets),
                PollIngressSingleResult::None
            ) {
                break;
            }
        }
        net.iface.poll_egress(now, &mut net.eth, &mut net.sockets);
    }
    if let Some(event) = net.sockets.get_mut::<dhcpv4::Socket>(net.dhcp).poll() {
        let mut servers = Vec::new();
        net.iface.update_ip_addrs(|ips| ips.clear());
        net.iface.routes_mut().remove_default_ipv4_route();
        if let dhcpv4::Event::Configured(config) = event {
            net.iface.update_ip_addrs(|ips| {
                let _ = ips.push(IpCidr::Ipv4(config.address));
            });
            if let Some(router) = config.router {
                let _ = net.iface.routes_mut().add_default_ipv4_route(router);
            }
            servers.extend(config.dns_servers.iter().copied().map(IpAddress::Ipv4));
        }
        let dns = net.sockets.get_mut::<dns::Socket>(net.dns);
        if let Some(query) = net.query.take() {
            dns.cancel_query(query);
        }
        net.result.clear();
        dns.update_servers(&servers);
    }
    if let Some((handle, deadline)) = net.remote {
        if now >= deadline || !linked || net.iface.ip_addrs().is_empty() {
            net.sockets.remove(handle);
            net.remote = None;
        } else {
            serve(net.sockets.get_mut::<tcp::Socket>(handle));
        }
    }
    if let Some(query) = net.query {
        match net.sockets.get_mut::<dns::Socket>(net.dns).get_query_result(query) {
            Err(dns::GetQueryResultError::Pending) => return,
            Err(_) => net.result = "DNS failed\n".into(),
            Ok(addresses) => {
                net.result.clear();
                for address in addresses {
                    let _ = writeln!(net.result, "DNS: {address}");
                }
            }
        }
        net.query = None;
    }
}

fn socket() -> tcp::Socket<'static> {
    let buffer = || tcp::SocketBuffer::new(alloc::vec![0; 1024]);
    tcp::Socket::new(buffer(), buffer())
}

// Only expose read-only diagnostics. Network bytes never enter the local shell.
pub fn remote(enable: usize) -> SyscallResult {
    let mut lock = NET.lock();
    let net = lock.as_mut().ok_or(Errno::ENOTSUP)?;
    if let Some((handle, _)) = net.remote.take() {
        net.sockets.remove(handle);
    }
    if enable == 0 {
        return Ok(0);
    }
    if net.iface.ip_addrs().is_empty() {
        return Err(Errno::EAGAIN);
    }
    let mut listener = socket();
    listener.listen(8023).map_err(|_| Errno::EINVAL)?;
    let deadline = Instant::from_millis((crate::timer::ticks() * 1000 / crate::timer::HZ) as i64 + 60000);
    net.remote = Some((net.sockets.add(listener), deadline));
    Ok(0)
}

fn serve(socket: &mut tcp::Socket<'_>) {
    if !socket.is_open() {
        let _ = socket.listen(8023);
    }
    if !socket.can_recv() || !socket.can_send() || socket.send_capacity() - socket.send_queue() < 128 {
        return;
    }
    let mut line = [0; 65];
    let Ok(n) = socket.peek_slice(&mut line) else { return };
    let Some(end) = line[..n].iter().position(|&b| b == b'\n') else {
        if n == line.len() {
            socket.abort();
        }
        return;
    };
    if socket.recv_slice(&mut line[..=end]).is_err() {
        return;
    }
    let command = line[..end].strip_suffix(b"\r").unwrap_or(&line[..end]);
    let response: &[u8] = match command {
        b"help" => b"help uptime version quit\r\n",
        b"version" => b"D3OS aarch64\r\n",
        b"uptime" => {
            let time = alloc::format!("{} s\r\n", crate::timer::ticks() / crate::timer::HZ);
            let _ = socket.send_slice(time.as_bytes());
            return;
        }
        b"quit" => {
            socket.close();
            return;
        }
        _ => b"Unknown command\r\n",
    };
    let _ = socket.send_slice(response);
}

/// Exercise the complete TCP path without changing the physical interface.
pub fn loopback() -> SyscallResult {
    use smoltcp::phy::{Loopback, Medium};
    let mut device = Loopback::new(Medium::Ethernet);
    let config = Config::new(EthernetAddress([2, 0, 0, 0, 0, 1]).into());
    let mut iface = Interface::new(config, &mut device, Instant::from_millis(0));
    let ip = IpAddress::v4(127, 0, 0, 1);
    iface.update_ip_addrs(|ips| ips.push(IpCidr::new(ip, 8)).unwrap());
    let mut sockets = SocketSet::new(Vec::new());
    let listener = sockets.add(socket());
    let client = sockets.add(socket());
    sockets.get_mut::<tcp::Socket>(listener).listen(8000).map_err(|_| Errno::EINVAL)?;
    sockets
        .get_mut::<tcp::Socket>(client)
        .connect(iface.context(), (ip, 8000), 49152)
        .map_err(|_| Errno::EINVAL)?;
    let mut sent = false;
    for step in 0..32 {
        iface.poll(Instant::from_millis(step * 50), &mut device, &mut sockets);
        let tx = sockets.get_mut::<tcp::Socket>(client);
        if !sent && tx.can_send() {
            sent = tx.send_slice(b"version\r\n").ok() == Some(9);
        }
        let rx = sockets.get_mut::<tcp::Socket>(listener);
        serve(rx);
        let mut data = [0; 32];
        let client = sockets.get_mut::<tcp::Socket>(client);
        if client.can_recv() && client.recv_slice(&mut data).ok() == Some(14) && &data[..14] == b"D3OS aarch64\r\n" {
            return Ok(0);
        }
    }
    Err(Errno::ECONNRESET)
}
