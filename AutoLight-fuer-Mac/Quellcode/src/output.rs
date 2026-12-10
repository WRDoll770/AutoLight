//! DMX output over Art-Net and sACN (E1.31), Art-Net node discovery (ArtPoll) and
//! sACN universe discovery announcements.

use crate::model::{parse_universe_list, NetConfig, Proto};
use crate::state::{lock, BindInfo, BindPort, IfaceInfo, NodeInfo, Shared};
use socket2::{Domain, Protocol, Socket, Type};
use std::collections::BTreeMap;
use std::net::{Ipv4Addr, SocketAddr, SocketAddrV4, UdpSocket};
use std::time::{Duration, Instant};

pub fn list_interfaces() -> Vec<IfaceInfo> {
    let mut v: Vec<IfaceInfo> = if_addrs::get_if_addrs()
        .unwrap_or_default()
        .into_iter()
        .filter_map(|i| match i.addr {
            if_addrs::IfAddr::V4(a) => {
                let bc = a.broadcast.unwrap_or_else(|| {
                    let ip = u32::from(a.ip);
                    let m = u32::from(a.netmask);
                    Ipv4Addr::from(ip | !m)
                });
                Some(IfaceInfo { name: i.name.clone(), ip: a.ip, broadcast: bc })
            }
            _ => None,
        })
        .collect();
    v.sort_by_key(|i| (i.ip.is_loopback(), i.ip));
    v
}

pub fn artnet_port_address(universe: u32, zero_based: bool) -> u16 {
    let pa = if zero_based { universe.saturating_sub(1) } else { universe };
    (pa & 0x7FFF) as u16
}

pub fn artnet_label(universe: u32, zero_based: bool) -> String {
    let pa = artnet_port_address(universe, zero_based);
    format!("{}:{}:{}", pa >> 8, (pa >> 4) & 0xF, pa & 0xF)
}

fn art_header(op: u16) -> Vec<u8> {
    let mut p = b"Art-Net\0".to_vec();
    p.extend_from_slice(&op.to_le_bytes());
    p.extend_from_slice(&[0, 14]);
    p
}

pub fn art_poll() -> Vec<u8> {
    let mut p = art_header(0x2000);
    p.push(0x02); // flags: send me ArtPollReply on change
    p.push(0x00); // diag priority
    p
}

pub fn art_dmx(port_address: u16, seq: u8, data: &[u8; 512]) -> Vec<u8> {
    let mut p = art_header(0x5000);
    p.push(seq);
    p.push(0);
    p.push((port_address & 0xFF) as u8);
    p.push(((port_address >> 8) & 0x7F) as u8);
    p.extend_from_slice(&512u16.to_be_bytes());
    p.extend_from_slice(data);
    p
}

/// One ArtPollReply. Nodes with more than 4 ports (Art-Net 4) send one reply per bind index,
/// each describing up to 4 ports with their own Net and Sub-Net.
#[derive(Clone, Debug)]
pub struct PollReply {
    pub ip: String,
    pub short: String,
    pub long: String,
    pub bind: BindInfo,
}

pub fn parse_poll_reply(b: &[u8]) -> Option<PollReply> {
    if b.len() < 194 || &b[0..8] != b"Art-Net\0" || u16::from_le_bytes([b[8], b[9]]) != 0x2100 {
        return None;
    }
    let ip = format!("{}.{}.{}.{}", b[10], b[11], b[12], b[13]);
    let text = |r: std::ops::Range<usize>| -> String {
        let s = &b[r];
        let end = s.iter().position(|c| *c == 0).unwrap_or(s.len());
        String::from_utf8_lossy(&s[..end]).trim().to_string()
    };
    let short = text(26..44);
    let long = text(44..108);
    let net = b[18] & 0x7F;
    let sub = b[19] & 0x0F;
    // BindIndex (byte 212): 1 = the root device; 0 means an older node without bind indexes
    let index = b.get(212).copied().filter(|v| *v > 0).unwrap_or(1);
    let nports = (b[173] as usize).min(4);
    let mut ports = vec![];
    for i in 0..nports {
        let ptype = b[174 + i];
        let base = ((net as u16) << 8) | ((sub as u16) << 4);
        ports.push(BindPort {
            port: i as u8 + 1,
            // bit 7 = can output DMX; some nodes leave the type at 0 for a plain DMX output
            output: ptype & 0x80 != 0 || ptype == 0,
            input: ptype & 0x40 != 0,
            out_pa: base | (b[190 + i] & 0x0F) as u16,
            in_pa: base | (b[186 + i] & 0x0F) as u16,
        });
    }
    Some(PollReply { ip, short, long, bind: BindInfo { index, net, sub, ports, last_seen: Instant::now() } })
}

/// ArtAddress: re-program Net, Sub-Net and the output universes of one bind index of a node.
/// `None` leaves a value as it is.
pub fn art_address(bind_index: u8, net: Option<u8>, sub: Option<u8>, sw_out: [Option<u8>; 4]) -> Vec<u8> {
    let mut p = art_header(0x6000);
    p.push(net.map(|n| 0x80 | (n & 0x7F)).unwrap_or(0x7F));
    p.push(bind_index.max(1));
    p.extend_from_slice(&[0u8; 18]); // short name: unchanged
    p.extend_from_slice(&[0u8; 64]); // long name: unchanged
    p.extend_from_slice(&[0x7F; 4]); // input universes: unchanged
    for v in sw_out {
        p.push(v.map(|v| 0x80 | (v & 0x0F)).unwrap_or(0x7F));
    }
    p.push(sub.map(|v| 0x80 | (v & 0x0F)).unwrap_or(0x7F));
    p.push(0xFF); // sACN priority: unchanged
    p.push(0x00); // command: none
    p
}

/// App universe for an Art-Net port address.
pub fn universe_of(pa: u16, zero_based: bool) -> u32 {
    pa as u32 + if zero_based { 1 } else { 0 }
}

/// Merge one reply into the node list: each bind index is kept on its own and replaced by its
/// newest reply, and the node's universes are all output ports of all its bind indexes.
pub fn merge_reply(nodes: &mut Vec<NodeInfo>, r: PollReply, zero_based: bool) {
    let node = match nodes.iter().position(|n| n.ip == r.ip && n.proto == Proto::ArtNet) {
        Some(i) => &mut nodes[i],
        None => {
            nodes.push(NodeInfo {
                ip: r.ip.clone(),
                short_name: String::new(),
                long_name: String::new(),
                universes: vec![],
                last_seen: Instant::now(),
                proto: Proto::ArtNet,
                binds: vec![],
            });
            nodes.last_mut().unwrap()
        }
    };
    // the root device (bind 1) names the node; others may carry port names
    if r.bind.index == 1 || node.short_name.is_empty() {
        node.short_name = r.short;
        node.long_name = r.long;
    }
    node.last_seen = Instant::now();
    match node.binds.iter_mut().find(|b| b.index == r.bind.index) {
        Some(b) => *b = r.bind,
        None => node.binds.push(r.bind),
    }
    node.binds.retain(|b| b.last_seen.elapsed() < Duration::from_secs(60));
    node.binds.sort_by_key(|b| b.index);
    let mut unis: Vec<u32> =
        node.binds.iter().flat_map(|b| b.ports.iter().filter(|p| p.output).map(|p| universe_of(p.out_pa, zero_based))).collect();
    unis.sort();
    unis.dedup();
    node.universes = unis;
}

const ACN_ID: &[u8; 12] = b"ASC-E1.17\0\0\0";

fn put_flags_len(p: &mut [u8], at: usize, total: usize) {
    let len = (total - at) as u16;
    let v = 0x7000 | (len & 0x0FFF);
    p[at..at + 2].copy_from_slice(&v.to_be_bytes());
}

fn source_name(p: &mut [u8], at: usize) {
    let name = b"AutoLight";
    p[at..at + name.len()].copy_from_slice(name);
}

pub fn sacn_packet(cid: &[u8; 16], universe: u16, priority: u8, seq: u8, data: &[u8; 512]) -> Vec<u8> {
    let total = 638;
    let mut p = vec![0u8; total];
    p[0..2].copy_from_slice(&0x0010u16.to_be_bytes());
    p[4..16].copy_from_slice(ACN_ID);
    put_flags_len(&mut p, 16, total);
    p[18..22].copy_from_slice(&4u32.to_be_bytes());
    p[22..38].copy_from_slice(cid);
    put_flags_len(&mut p, 38, total);
    p[40..44].copy_from_slice(&2u32.to_be_bytes());
    source_name(&mut p, 44);
    p[108] = priority;
    p[111] = seq;
    p[113..115].copy_from_slice(&universe.to_be_bytes());
    put_flags_len(&mut p, 115, total);
    p[117] = 0x02;
    p[118] = 0xA1;
    p[121..123].copy_from_slice(&1u16.to_be_bytes());
    p[123..125].copy_from_slice(&513u16.to_be_bytes());
    p[125] = 0;
    p[126..638].copy_from_slice(data);
    p
}

pub fn sacn_discovery(cid: &[u8; 16], universes: &[u16]) -> Vec<u8> {
    let list: Vec<u16> = universes.iter().copied().take(512).collect();
    let total = 120 + 2 * list.len();
    let mut p = vec![0u8; total];
    p[0..2].copy_from_slice(&0x0010u16.to_be_bytes());
    p[4..16].copy_from_slice(ACN_ID);
    put_flags_len(&mut p, 16, total);
    p[18..22].copy_from_slice(&8u32.to_be_bytes());
    p[22..38].copy_from_slice(cid);
    put_flags_len(&mut p, 38, total);
    p[40..44].copy_from_slice(&2u32.to_be_bytes());
    source_name(&mut p, 44);
    put_flags_len(&mut p, 112, total);
    p[114..118].copy_from_slice(&1u32.to_be_bytes());
    for (i, u) in list.iter().enumerate() {
        p[120 + 2 * i..122 + 2 * i].copy_from_slice(&u.to_be_bytes());
    }
    p
}

fn sacn_multicast(u: u16) -> Ipv4Addr {
    Ipv4Addr::new(239, 255, (u >> 8) as u8, (u & 0xFF) as u8)
}

struct Sockets {
    iface: String,
    art: Option<UdpSocket>,
    sacn: Option<UdpSocket>,
    bcast: Vec<Ipv4Addr>,
    bound: String,
}

fn open_sockets(iface: &str, ifaces: &[IfaceInfo]) -> (Sockets, Option<String>) {
    let ip: Option<Ipv4Addr> = iface.parse().ok();
    let mut err = None;
    let mut bound = String::new();
    let art = (|| -> std::io::Result<UdpSocket> {
        let s = Socket::new(Domain::IPV4, Type::DGRAM, Some(Protocol::UDP))?;
        s.set_reuse_address(true)?;
        s.set_broadcast(true)?;
        let a = SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::UNSPECIFIED, 6454));
        if s.bind(&a.into()).is_err() {
            let a = SocketAddr::V4(SocketAddrV4::new(ip.unwrap_or(Ipv4Addr::UNSPECIFIED), 0));
            s.bind(&a.into())?;
        }
        s.set_nonblocking(true)?;
        Ok(s.into())
    })();
    let art = match art {
        Ok(s) => {
            bound = format!("Art-Net: {}", s.local_addr().map(|a| a.to_string()).unwrap_or_default());
            Some(s)
        }
        Err(e) => {
            err = Some(format!("Art-Net-Socket: {e}"));
            None
        }
    };
    let sacn = (|| -> std::io::Result<UdpSocket> {
        let s = Socket::new(Domain::IPV4, Type::DGRAM, Some(Protocol::UDP))?;
        s.set_reuse_address(true)?;
        let a = SocketAddr::V4(SocketAddrV4::new(ip.unwrap_or(Ipv4Addr::UNSPECIFIED), 0));
        s.bind(&a.into())?;
        if let Some(ip) = ip {
            let _ = s.set_multicast_if_v4(&ip);
        }
        let _ = s.set_multicast_ttl_v4(8);
        s.set_nonblocking(true)?;
        Ok(s.into())
    })();
    let sacn = match sacn {
        Ok(s) => Some(s),
        Err(e) => {
            err = Some(format!("sACN-Socket: {e}"));
            None
        }
    };
    let bcast = match ip {
        Some(ip) => ifaces.iter().filter(|i| i.ip == ip).map(|i| i.broadcast).collect(),
        None => {
            let mut v: Vec<Ipv4Addr> = ifaces.iter().filter(|i| !i.ip.is_loopback()).map(|i| i.broadcast).collect();
            v.push(Ipv4Addr::BROADCAST);
            v.dedup();
            v
        }
    };
    (Sockets { iface: iface.to_string(), art, sacn, bcast, bound }, err)
}

pub fn spawn(shared: Shared) {
    std::thread::Builder::new()
        .name("output".into())
        .spawn(move || run(shared))
        .expect("output thread");
}

fn run(shared: Shared) {
    let seed = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(1);
    let mut cid = [0u8; 16];
    for (i, b) in cid.iter_mut().enumerate() {
        *b = ((seed >> ((i % 8) * 8)) as u8) ^ (i as u8).wrapping_mul(37);
    }
    let mut ifaces = list_interfaces();
    let mut socks: Option<Sockets> = None;
    let mut art_seq: u8 = 1;
    let mut sacn_seq: BTreeMap<u16, u8> = BTreeMap::new();
    let mut last_poll = Instant::now() - Duration::from_secs(60);
    let mut last_disc = Instant::now() - Duration::from_secs(60);
    let mut last_stat = Instant::now();
    let mut sent_count: u64 = 0;
    let mut last_iface_scan = Instant::now();
    let mut buf = [0u8; 1500];
    {
        lock(&shared).net.interfaces = ifaces.clone();
    }
    loop {
        let (cfg, dmx, enabled, discover_now): (NetConfig, BTreeMap<u32, [u8; 512]>, bool, bool) = {
            let mut c = lock(&shared);
            let d = std::mem::take(&mut c.discover_now);
            (c.show.net.clone(), c.dmx.clone(), c.output_enabled, d)
        };
        if last_iface_scan.elapsed() > Duration::from_secs(10) || discover_now {
            ifaces = list_interfaces();
            last_iface_scan = Instant::now();
            lock(&shared).net.interfaces = ifaces.clone();
        }
        if socks.as_ref().map(|s| s.iface != cfg.iface_ip).unwrap_or(true) {
            let (s, err) = open_sockets(&cfg.iface_ip, &ifaces);
            let mut c = lock(&shared);
            c.net.error = err;
            c.net.bound = s.bound.clone();
            c.net.nodes.clear();
            socks = Some(s);
        }
        let s = socks.as_ref().unwrap();
        let mut errors: Option<String> = None;

        // receive ArtPollReplies
        if let Some(art) = &s.art {
            let mut found = vec![];
            while let Ok((n, _from)) = art.recv_from(&mut buf) {
                if let Some(r) = parse_poll_reply(&buf[..n]) {
                    found.push(r);
                }
            }
            if !found.is_empty() {
                let mut c = lock(&shared);
                for r in found {
                    merge_reply(&mut c.net.nodes, r, cfg.artnet_zero_based);
                }
            }
            // port changes asked for in the app (ArtAddress), then ask again what the node has
            let cmds = std::mem::take(&mut lock(&shared).net.to_send);
            if !cmds.is_empty() {
                for (ip, p) in cmds {
                    if let Ok(ip) = ip.parse::<Ipv4Addr>() {
                        if let Err(e) = art.send_to(&p, SocketAddrV4::new(ip, 6454)) {
                            lock(&shared).net.error = Some(format!("ArtAddress an {ip}: {e}"));
                        }
                    }
                }
                lock(&shared).discover_now = true;
            }
        }

        if !enabled {
            std::thread::sleep(Duration::from_millis(50));
            continue;
        }

        // discovery
        if cfg.artnet && (discover_now || (cfg.auto_discovery && last_poll.elapsed() > Duration::from_secs(3))) {
            if let Some(art) = &s.art {
                let p = art_poll();
                for b in &s.bcast {
                    if let Err(e) = art.send_to(&p, SocketAddrV4::new(*b, 6454)) {
                        errors = Some(format!("ArtPoll an {b}: {e}"));
                    }
                }
            }
            last_poll = Instant::now();
            lock(&shared).net.last_poll = Some(last_poll);
        }
        let universes: Vec<u32> = dmx.keys().copied().collect();
        if cfg.sacn && (discover_now || last_disc.elapsed() > Duration::from_secs(10)) {
            if let Some(sock) = &s.sacn {
                let list: Vec<u16> = universes.iter().map(|u| (*u).clamp(1, 63999) as u16).collect();
                let p = sacn_discovery(&cid, &list);
                let _ = sock.send_to(&p, SocketAddrV4::new(Ipv4Addr::new(239, 255, 250, 214), 5568));
            }
            last_disc = Instant::now();
        }

        // DMX
        let nodes: Vec<NodeInfo> = lock(&shared).net.nodes.clone();
        let manual: Vec<(Proto, Ipv4Addr, Vec<u32>)> = cfg
            .manual_nodes
            .iter()
            .filter(|n| n.enabled)
            .filter_map(|n| n.ip.trim().parse::<Ipv4Addr>().ok().map(|ip| (n.proto, ip, parse_universe_list(&n.universes))))
            .collect();
        for (u, data) in &dmx {
            if cfg.artnet {
                if let Some(art) = &s.art {
                    let pa = artnet_port_address(*u, cfg.artnet_zero_based);
                    let p = art_dmx(pa, art_seq, data);
                    let mut dests: Vec<Ipv4Addr> = vec![];
                    if cfg.artnet_broadcast {
                        dests.extend(s.bcast.iter().copied());
                    } else {
                        for n in &nodes {
                            if n.proto == Proto::ArtNet && n.universes.contains(u) {
                                if let Ok(ip) = n.ip.parse() {
                                    dests.push(ip);
                                }
                            }
                        }
                    }
                    for (pr, ip, us) in &manual {
                        if *pr == Proto::ArtNet && us.contains(u) {
                            dests.push(*ip);
                        }
                    }
                    dests.sort();
                    dests.dedup();
                    for d in dests {
                        match art.send_to(&p, SocketAddrV4::new(d, 6454)) {
                            Ok(_) => sent_count += 1,
                            Err(e) => errors = Some(format!("Art-Net an {d}: {e}")),
                        }
                    }
                }
            }
            if cfg.sacn {
                if let Some(sock) = &s.sacn {
                    let su = (*u).clamp(1, 63999) as u16;
                    let seq = sacn_seq.entry(su).or_insert(0);
                    *seq = seq.wrapping_add(1);
                    let p = sacn_packet(&cid, su, cfg.sacn_priority.min(200), *seq, data);
                    let mut dests: Vec<Ipv4Addr> = vec![];
                    if cfg.sacn_multicast {
                        dests.push(sacn_multicast(su));
                    }
                    for (pr, ip, us) in &manual {
                        if *pr == Proto::Sacn && us.contains(u) {
                            dests.push(*ip);
                        }
                    }
                    for d in dests {
                        match sock.send_to(&p, SocketAddrV4::new(d, 5568)) {
                            Ok(_) => sent_count += 1,
                            Err(e) => errors = Some(format!("sACN an {d}: {e}")),
                        }
                    }
                }
            }
        }
        art_seq = art_seq.wrapping_add(1).max(1);
        if last_stat.elapsed() > Duration::from_millis(1000) {
            let el = last_stat.elapsed().as_secs_f32();
            let mut c = lock(&shared);
            c.net.packets += sent_count;
            c.net.pps = sent_count as f32 / el;
            c.net.sent_universes = universes.clone();
            if errors.is_some() || c.net.error.as_deref().map(|e| !e.contains("Socket")).unwrap_or(true) {
                c.net.error = errors.clone();
            }
            c.net.nodes.retain(|n| n.last_seen.elapsed() < Duration::from_secs(60));
            sent_count = 0;
            last_stat = Instant::now();
        }
        let fps = cfg.fps.clamp(1, 44);
        std::thread::sleep(Duration::from_millis(1000 / fps as u64));
    }
}

/// A made-up ArtPollReply (for tests and the screenshot preview).
pub fn fake_poll_reply(ip: [u8; 4], name: &str, bind: u8, net: u8, sub: u8, sw_out: [u8; 4]) -> Vec<u8> {
    let mut b = vec![0u8; 239];
    b[0..8].copy_from_slice(b"Art-Net\0");
    b[8..10].copy_from_slice(&0x2100u16.to_le_bytes());
    b[10..14].copy_from_slice(&ip);
    b[18] = net;
    b[19] = sub;
    let n = name.as_bytes();
    b[26..26 + n.len().min(17)].copy_from_slice(&n[..n.len().min(17)]);
    b[173] = 4;
    for k in 0..4 {
        b[174 + k] = 0x80;
        b[190 + k] = sw_out[k];
    }
    b[212] = bind;
    b
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn eight_port_node_with_two_bind_indexes() {
        // the node from the GrandMA3 screenshot: BindIndex 1 = 0,1,2,0 and BindIndex 2 = 1,1,1,6
        let mut nodes = vec![];
        for (bind, sw) in [(1u8, [0u8, 1, 2, 0]), (2, [1, 1, 1, 6])] {
            let raw = fake_poll_reply([10, 168, 1, 201], "ArtNet To DMX-8", bind, 0, 0, sw);
            merge_reply(&mut nodes, parse_poll_reply(&raw).unwrap(), true);
        }
        assert_eq!(nodes.len(), 1, "both bind indexes belong to one node");
        let n = &nodes[0];
        assert_eq!(n.binds.len(), 2);
        assert_eq!(n.binds.iter().map(|b| b.ports.len()).sum::<usize>(), 8);
        assert_eq!(n.universes, vec![1, 2, 3, 7]);
        // a later reply for bind 2 replaces its ports instead of piling up
        let raw = fake_poll_reply([10, 168, 1, 201], "ArtNet To DMX-8", 2, 0, 0, [4, 5, 6, 7]);
        merge_reply(&mut nodes, parse_poll_reply(&raw).unwrap(), true);
        assert_eq!(nodes[0].universes, vec![1, 2, 3, 5, 6, 7, 8]);
        // ArtAddress for bind 2: right length, bind index and programmed values
        let p = art_address(2, Some(0), Some(1), [Some(0), Some(1), None, Some(3)]);
        assert_eq!(p.len(), 107);
        assert_eq!(p[13], 2);
        assert_eq!(&p[100..104], &[0x80, 0x81, 0x7F, 0x83]);
        assert_eq!(p[104], 0x81);
    }
    #[test]
    fn packet_sizes() {
        let d = [0u8; 512];
        assert_eq!(art_dmx(0, 1, &d).len(), 18 + 512);
        assert_eq!(sacn_packet(&[0; 16], 1, 100, 0, &d).len(), 638);
        assert_eq!(artnet_label(1, true), "0:0:0");
        assert_eq!(artnet_label(17, true), "0:1:0");
    }
}
