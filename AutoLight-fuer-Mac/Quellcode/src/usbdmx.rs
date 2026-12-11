//! DMX straight out of a USB interface: Eurolite USB-DMX512 PRO (and the Enttec DMX USB Pro,
//! which speaks the same protocol), or a plain FTDI USB-serial adapter with an RS-485 driver
//! (Enttec Open DMX USB and its clones), for which the computer makes the DMX signal itself:
//!
//! * The interface is a serial port (FTDI, "/dev/cu.usbserial-…" on the Mac): the Eurolite PRO
//!   at 250 000 baud (as OLA does for it), the Enttec Pro at 57 600; the port is opened exclusively.
//! * Every frame is one "Send DMX" message: 0x7E, label 6, length (513, little endian), start
//!   code 0, the 512 channels, 0xE7.
//! * Writing one frame takes about 23 ms, so frames go out on a fixed time grid (default
//!   40 per second) instead of "as fast as possible", which made the movers stutter.
//! * Only one program can have the port open: close other lighting software first.
//! * Open DMX / generic FTDI: 250 000 baud, 8 data bits, 2 stop bits. Each frame is a break
//!   (line held low, at least 88 µs), the mark after break, then start code 0 and the 512
//!   channels as plain bytes. The next break may only start once the last byte is out on the
//!   wire (513 × 44 µs ≈ 22.6 ms), so these adapters run at 40 frames per second at most.
//! * When AutoLight ends or the output is switched off, a black frame is sent first.

use crate::model::UsbDriver;
use crate::state::{Shared, lock};
use std::io::Write;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

/// Set when the program ends: the USB thread sends a black frame and stops.
pub static SHUTDOWN: AtomicBool = AtomicBool::new(false);
/// The USB thread has sent its black frame after SHUTDOWN.
pub static USB_DONE: AtomicBool = AtomicBool::new(true);

/// One "Send DMX" message of the Enttec Pro protocol.
pub fn frame(uni: &[u8; 512]) -> Vec<u8> {
    let len = 513u16;
    let mut f = Vec::with_capacity(518);
    f.extend_from_slice(&[0x7E, 6, (len & 0xFF) as u8, (len >> 8) as u8, 0x00]);
    f.extend_from_slice(uni);
    f.push(0xE7);
    f
}

/// One frame for a raw (Open DMX) adapter: start code 0, then the 512 channels.
pub fn raw_frame(uni: &[u8; 512]) -> Vec<u8> {
    let mut f = Vec::with_capacity(513);
    f.push(0);
    f.extend_from_slice(uni);
    f
}

/// Time on the wire for one raw frame: 513 slots of 11 bits at 250 000 baud.
const RAW_FRAME_TIME: Duration = Duration::from_micros(513 * 44 + 200);

fn io(e: serialport::Error) -> std::io::Error {
    std::io::Error::other(e.to_string())
}

/// Sends one universe the way the interface wants it. `busy_until` = when the last raw frame
/// has left the adapter (a break before that would cut it off).
fn send(p: &mut Box<dyn serialport::SerialPort>, driver: UsbDriver, uni: &[u8; 512], busy_until: &mut Instant) -> std::io::Result<()> {
    match driver {
        UsbDriver::OpenDmx => {
            let now = Instant::now();
            if now < *busy_until {
                std::thread::sleep(*busy_until - now);
            }
            p.set_break().map_err(io)?;
            std::thread::sleep(Duration::from_micros(120));
            p.clear_break().map_err(io)?;
            std::thread::sleep(Duration::from_micros(16));
            let start = Instant::now();
            p.write_all(&raw_frame(uni))?;
            p.flush()?;
            *busy_until = start + RAW_FRAME_TIME;
            Ok(())
        }
        _ => p.write_all(&frame(uni)),
    }
}

/// Serial ports that can be a USB-DMX interface (FTDI and similar), best guess first.
pub fn ports() -> Vec<String> {
    let mut out: Vec<String> = match serialport::available_ports() {
        Ok(list) => list.into_iter().map(|p| p.port_name).collect(),
        Err(_) => vec![],
    };
    // macOS: use the call-out device, not the tty (that one waits for a carrier)
    out.retain(|p| !p.starts_with("/dev/tty.") && !p.contains("Bluetooth") && !p.contains("debug-console"));
    if let Ok(dir) = std::fs::read_dir("/dev") {
        for e in dir.flatten() {
            let n = format!("/dev/{}", e.file_name().to_string_lossy());
            if n.starts_with("/dev/cu.usbserial") && !out.contains(&n) {
                out.push(n);
            }
        }
    }
    out.sort_by_key(|p| (!is_usb_serial(p), p.clone()));
    out
}

/// A USB serial port (macOS: cu.usbserial / cu.usbmodem, Linux: ttyUSB / ttyACM).
fn is_usb_serial(p: &str) -> bool {
    ["usbserial", "usbmodem", "ttyUSB", "ttyACM"].iter().any(|k| p.contains(k))
}

/// The port to use: the one chosen, else the first USB serial port (best guess first).
pub fn pick_port(chosen: &str, available: &[String]) -> Option<String> {
    if !chosen.trim().is_empty() {
        return Some(chosen.trim().to_string());
    }
    available.iter().find(|p| is_usb_serial(p)).cloned()
}

pub fn spawn(shared: Shared) {
    std::thread::Builder::new().name("usb-dmx".into()).spawn(move || run(shared)).expect("usb thread");
}

fn set_status(shared: &Shared, ok: bool, s: String) {
    let mut c = lock(shared);
    c.net.usb_ok = ok;
    c.net.usb_status = s;
}

fn run(shared: Shared) {
    let mut port: Option<(String, Box<dyn serialport::SerialPort>)> = None;
    let mut last_try = Instant::now() - Duration::from_secs(60);
    let mut last_scan = Instant::now() - Duration::from_secs(60);
    let mut next = Instant::now();
    let mut frames: u64 = 0;
    let mut fps_at = Instant::now();
    let mut available: Vec<String> = vec![];
    let mut busy_until = Instant::now();
    let mut driver = UsbDriver::Aus;
    loop {
        let shutdown = SHUTDOWN.load(Ordering::SeqCst);
        let (cfg, out_fps, enabled, uni, rescan) = {
            let mut c = lock(&shared);
            let rescan = std::mem::take(&mut c.net.usb_rescan);
            let cfg = c.show.net.usb.clone();
            (cfg.clone(), c.show.net.fps, c.output_enabled, c.dmx.get(&cfg.universe).copied().unwrap_or([0u8; 512]), rescan)
        };
        if rescan || last_scan.elapsed() > Duration::from_secs(3) {
            available = ports();
            last_scan = Instant::now();
            lock(&shared).net.usb_ports = available.clone();
        }
        let on = cfg.driver != UsbDriver::Aus && enabled && !shutdown;
        if on {
            USB_DONE.store(false, Ordering::SeqCst);
        }
        let want = if on { pick_port(&cfg.port, &available) } else { None };
        // close (with a black frame) when switched off, another port or another interface is chosen
        if let Some((name, p)) = &mut port {
            if want.as_deref() != Some(name.as_str()) || cfg.driver != driver {
                let _ = send(p, driver, &[0u8; 512], &mut busy_until);
                let _ = p.flush();
                port = None;
            }
        }
        if shutdown {
            USB_DONE.store(true, Ordering::SeqCst);
        }
        if !on {
            let s = if cfg.driver == UsbDriver::Aus {
                "aus".to_string()
            } else if shutdown {
                "beendet".to_string()
            } else {
                "Ausgabe gestoppt".to_string()
            };
            set_status(&shared, false, s);
            std::thread::sleep(Duration::from_millis(100));
            continue;
        }
        let Some(want) = want else {
            set_status(&shared, false, "Kein USB-DMX-Interface gefunden – Kabel eingesteckt?".into());
            std::thread::sleep(Duration::from_millis(500));
            continue;
        };
        if port.is_none() {
            if last_try.elapsed() < Duration::from_secs(2) {
                std::thread::sleep(Duration::from_millis(50));
                continue;
            }
            last_try = Instant::now();
            match serialport::new(&want, cfg.driver.baud())
                .data_bits(serialport::DataBits::Eight)
                .stop_bits(if cfg.driver == UsbDriver::OpenDmx { serialport::StopBits::Two } else { serialport::StopBits::One })
                .parity(serialport::Parity::None)
                .flow_control(serialport::FlowControl::None)
                .timeout(Duration::from_millis(500))
                .open()
            {
                Ok(p) => {
                    port = Some((want.clone(), p));
                    driver = cfg.driver;
                    busy_until = Instant::now();
                    next = Instant::now();
                    frames = 0;
                    fps_at = Instant::now();
                }
                Err(e) => {
                    let hint = if e.to_string().to_lowercase().contains("busy") || e.to_string().contains("exclusive") {
                        " – ist noch ein anderes Licht-Programm offen?"
                    } else {
                        ""
                    };
                    set_status(&shared, false, format!("{want} lässt sich nicht öffnen: {e}{hint}"));
                    continue;
                }
            }
        }
        // a raw frame takes 22.6 ms on the wire: at most 40 of them per second
        let max_fps = if driver == UsbDriver::OpenDmx { 40 } else { 44 };
        let fps = out_fps.clamp(10, max_fps) as f64;
        let period = Duration::from_secs_f64(1.0 / fps);
        let now = Instant::now();
        if now < next {
            std::thread::sleep(next - now);
        }
        next += period;
        if Instant::now() > next + period * 4 {
            // fell behind (the write blocked): start a new grid instead of sending a burst
            next = Instant::now() + period;
        }
        let (name, p) = port.as_mut().unwrap();
        match send(p, driver, &uni, &mut busy_until) {
            Ok(()) => {
                frames += 1;
                if fps_at.elapsed() >= Duration::from_secs(1) {
                    let rate = frames as f64 / fps_at.elapsed().as_secs_f64();
                    frames = 0;
                    fps_at = Instant::now();
                    set_status(&shared, true, format!("{} an {name}, Universum {}, {rate:.0} Bilder/s", cfg.driver.label(), cfg.universe));
                }
            }
            Err(e) => {
                set_status(&shared, false, format!("Schreibfehler auf {name}: {e} – versuche es neu"));
                port = None;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn enttec_frame() {
        let mut u = [0u8; 512];
        u[0] = 255;
        u[511] = 7;
        let f = frame(&u);
        assert_eq!(f.len(), 518);
        assert_eq!(&f[..6], &[0x7E, 6, 0x01, 0x02, 0x00, 255]);
        assert_eq!(f[516], 7);
        assert_eq!(f[517], 0xE7);
    }

    #[test]
    fn open_dmx_frame() {
        let mut u = [0u8; 512];
        u[0] = 200;
        u[511] = 9;
        let f = raw_frame(&u);
        assert_eq!(f.len(), 513);
        assert_eq!((f[0], f[1], f[512]), (0, 200, 9));
        assert_eq!(UsbDriver::OpenDmx.baud(), 250_000);
        assert!(RAW_FRAME_TIME < Duration::from_secs_f64(1.0 / 40.0));
    }

    #[test]
    fn port_choice() {
        let av = vec!["/dev/cu.usbserial-XYZ".to_string()];
        assert_eq!(pick_port("", &av).as_deref(), Some("/dev/cu.usbserial-XYZ"));
        assert_eq!(pick_port(" /dev/cu.foo ", &av).as_deref(), Some("/dev/cu.foo"));
        assert_eq!(pick_port("", &[]), None);
        let linux = vec!["/dev/ttyS0".to_string(), "/dev/ttyUSB0".to_string()];
        assert_eq!(pick_port("", &linux).as_deref(), Some("/dev/ttyUSB0"));
    }

    /// A port that is not there: the thread says so and keeps trying (no crash, no hang).
    #[test]
    fn missing_port_is_reported() {
        let mut show = crate::model::Show::default();
        show.net.usb.driver = UsbDriver::EurolitePro;
        show.net.usb.port = "/dev/cu.autolight-test-gibt-es-nicht".into();
        let shared = std::sync::Arc::new(std::sync::Mutex::new(crate::state::Core::new(show)));
        spawn(shared.clone());
        let t0 = Instant::now();
        loop {
            let st = lock(&shared).net.usb_status.clone();
            if st.contains("lässt sich nicht öffnen") {
                assert!(!lock(&shared).net.usb_ok);
                break;
            }
            assert!(t0.elapsed() < Duration::from_secs(5), "Status: {st}");
            std::thread::sleep(Duration::from_millis(20));
        }
    }
}
