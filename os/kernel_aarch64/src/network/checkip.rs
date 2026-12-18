//! QEMU stream netdev over the mini UART. Each Ethernet frame starts with
//! a big-endian byte count. UART0 stays available for the shell.
use super::*;
use bcm2711_hal::arch_timer::{now, programmed_frequency};
use smoltcp::phy::{self, Device, DeviceCapabilities};

const IO: *mut u32 = 0xfe21_5040 as *mut u32;
const LSR: *const u32 = 0xfe21_5054 as *const u32;
const MTU: usize = 1514;
const HOST: &str = "checkip.amazonaws.com";

#[derive(Default)]
struct Stream {
    bytes: Vec<u8>,
}

struct Tx;
struct Rx(Vec<u8>);

impl phy::RxToken for Rx {
    fn consume<R, F: FnOnce(&[u8]) -> R>(self, f: F) -> R {
        f(&self.0)
    }
}

impl phy::TxToken for Tx {
    fn consume<R, F: FnOnce(&mut [u8]) -> R>(self, len: usize, f: F) -> R {
        let mut frame = alloc::vec![0; len];
        let result = f(&mut frame);
        for byte in (len as u32).to_be_bytes().into_iter().chain(frame) {
            // QEMU's AUX transmitter accepts a byte on each write.
            unsafe { IO.write_volatile(byte.into()) };
        }
        result
    }
}

impl Device for Stream {
    type RxToken<'a> = Rx;
    type TxToken<'a> = Tx;

    fn capabilities(&self) -> DeviceCapabilities {
        let mut caps = DeviceCapabilities::default();
        caps.max_transmission_unit = MTU;
        caps
    }

    fn transmit(&mut self, _: Instant) -> Option<Tx> {
        Some(Tx)
    }

    fn receive(&mut self, _: Instant) -> Option<(Rx, Tx)> {
        // Keep partial frames across polls, including split length prefixes.
        for _ in 0..MTU + 4 {
            if unsafe { LSR.read_volatile() } & 1 == 0 {
                break;
            }
            self.bytes.push(unsafe { IO.read_volatile() } as u8);
            if self.bytes.len() >= 4 {
                let len = u32::from_be_bytes(self.bytes[..4].try_into().unwrap()) as usize;
                if len > MTU || len == 0 {
                    self.bytes.clear();
                    return None;
                }
                if self.bytes.len() == 4 + len {
                    let frame = self.bytes[4..].to_vec();
                    self.bytes.clear();
                    return Some((Rx(frame), Tx));
                }
            }
        }
        None
    }
}

pub fn run(out: &mut impl Write) {
    if let Err(reason) = fetch(out) {
        let _ = writeln!(out, "CheckIP failed: {reason}");
    }
}

fn fetch(out: &mut impl Write) -> Result<(), &'static str> {
    let mut eth = Stream::default();
    let mut config = Config::new(EthernetAddress([0x52, 0x54, 0, 0x12, 0x34, 0x56]).into());
    config.random_seed = now().ticks();
    let mut iface = Interface::new(config, &mut eth, Instant::from_millis(0));
    let mut sockets = SocketSet::new(Vec::new());
    let dhcp = sockets.add(dhcpv4::Socket::new());
    let dns = sockets.add(dns::Socket::new(&[], Vec::new()));
    let client = sockets.add(socket());
    let start = now().ticks();
    let mut query = None;
    let mut sent = false;
    let mut response = Vec::new();
    let _ = writeln!(out, "DHCP: requesting IPv4 lease");
    loop {
        let ms = now().ticks().wrapping_sub(start) * 1000 / programmed_frequency();
        if ms >= 15000 {
            return Err("timeout");
        }
        let time = Instant::from_millis(ms as i64);
        iface.poll_maintenance(time);
        iface.poll_ingress_single(time, &mut eth, &mut sockets);
        iface.poll_egress(time, &mut eth, &mut sockets);
        if iface.ip_addrs().is_empty() {
            if let Some(dhcpv4::Event::Configured(lease)) = sockets.get_mut::<dhcpv4::Socket>(dhcp).poll() {
                let gateway = lease.router.ok_or("no gateway")?;
                let server = *lease.dns_servers.first().ok_or("no DNS server")?;
                let _ = writeln!(out, "DHCP: {} gateway {} DNS {}", lease.address, gateway, server);
                iface.update_ip_addrs(|ips| ips.push(IpCidr::Ipv4(lease.address)).unwrap());
                iface.routes_mut().add_default_ipv4_route(gateway).map_err(|_| "route")?;
                let resolver = sockets.get_mut::<dns::Socket>(dns);
                resolver.update_servers(&[IpAddress::Ipv4(server)]);
                query = Some(resolver.start_query(iface.context(), HOST, DnsQueryType::A).map_err(|_| "DNS request")?);
            }
            continue;
        }
        if let Some(handle) = query {
            let answers = match sockets.get_mut::<dns::Socket>(dns).get_query_result(handle) {
                Err(dns::GetQueryResultError::Pending) => continue,
                Err(_) => return Err("DNS lookup"),
                Ok(values) => values,
            };
            let ip = *answers.first().ok_or("no A record")?;
            let _ = writeln!(out, "DNS: {HOST} -> {ip}");
            sockets
                .get_mut::<tcp::Socket>(client)
                .connect(iface.context(), (ip, 80), 49152)
                .map_err(|_| "TCP connect")?;
            query = None;
        }
        let tcp = sockets.get_mut::<tcp::Socket>(client);
        if !tcp.is_open() && !sent {
            return Err("connection refused");
        }
        if tcp.can_send() && !sent {
            let _ = writeln!(out, "TCP: connected to port 80, GET /");
            let request = alloc::format!("GET / HTTP/1.0\r\nHost: {HOST}\r\nConnection: close\r\n\r\n");
            if tcp.send_slice(request.as_bytes()).ok() != Some(request.len()) {
                return Err("HTTP request");
            }
            sent = true;
        }
        if tcp.can_recv() {
            let mut chunk = [0; 512];
            let n = tcp.recv_slice(&mut chunk).map_err(|_| "TCP read")?;
            if response.len() + n > 4096 {
                return Err("response too large");
            }
            response.extend_from_slice(&chunk[..n]);
        } else if sent && !tcp.may_recv() {
            tcp.close();
            iface.poll_egress(time, &mut eth, &mut sockets);
            let text = core::str::from_utf8(&response).map_err(|_| "invalid response")?;
            let (headers, body) = text.split_once("\r\n\r\n").ok_or("missing headers")?;
            if headers.split_ascii_whitespace().nth(1) != Some("200") {
                return Err("HTTP status");
            }
            let ip = body.trim().parse::<core::net::Ipv4Addr>().map_err(|_| "invalid IPv4 response")?;
            let _ = writeln!(out, "HTTP 200, public IPv4: {ip}");
            return Ok(());
        }
    }
}
