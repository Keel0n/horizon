//! The pad over hidapi, and the thread that writes to it: writes block (a Bluetooth report can
//! take milliseconds), so the game only hands over what the pad should do.
#[cfg(not(target_os = "ios"))]
use crate::retry::{RETRY_INTERVAL, RetryBudget};
#[cfg(not(target_os = "ios"))]
use crate::workers::{RUMBLE_WAIT, Workers};
#[cfg(not(target_os = "ios"))]
use crate::{DEFAULT_LIGHTBAR, Output, PLAYER_1, Vibration, is_dualsense};
use crate::{TRIGGER_OFF, TriggerEffect};
#[cfg(not(target_os = "ios"))]
use hidapi::{BusType, HidApi, HidDevice, HidResult};
use std::sync::Arc;
#[cfg(not(target_os = "ios"))]
use std::sync::atomic::AtomicBool;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::mpsc::Sender;
#[cfg(not(target_os = "ios"))]
use std::sync::mpsc::{self, RecvTimeoutError};
use std::time::Duration;
use std::time::Instant;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Transport {
    Usb,
    Bluetooth,
}

/// An open DualSense.
#[cfg(not(target_os = "ios"))]
pub struct DualSense {
    device: HidDevice,
    transport: Transport,
    vibration: Vibration,
    /// The Bluetooth report's sequence number.
    seq: u8,
}

/// Whether a pad on Bluetooth may be written to. Any output report, and even reading a feature
/// report, switches it to its full input report (0x31) until it is turned off (SDL_hints.h,
/// `SDL_HINT_JOYSTICK_ENHANCED_REPORTS`; SDL_hidapi_ps5.c). Linux's `hid-playstation` has
/// already switched it and reads that report, but gilrs on macOS and Windows parses the simple
/// report 0x01 and would stop seeing the pad: there it waits for `HORIZON_DUALSENSE_BT=1`.
pub fn bluetooth_allowed() -> bool {
    cfg!(target_os = "linux") || std::env::var_os("HORIZON_DUALSENSE_BT").is_some_and(|v| v == "1")
}

#[cfg(not(target_os = "ios"))]
impl DualSense {
    /// The first DualSense hidapi lists, USB before Bluetooth (as SDL); `None` when there is
    /// none, an error when it can't be opened (Linux without access to its hidraw node).
    pub fn open(api: &HidApi) -> Option<HidResult<Self>> {
        static SKIPPED: AtomicBool = AtomicBool::new(false);
        let bluetooth = |d: &&hidapi::DeviceInfo| matches!(d.bus_type(), BusType::Bluetooth);
        let pads = api
            .device_list()
            .filter(|d| is_dualsense(d.vendor_id(), d.product_id()));
        let (wireless, wired): (Vec<_>, Vec<_>) = pads.partition(bluetooth);
        let info = match wired.first() {
            Some(info) => info,
            None if bluetooth_allowed() => wireless.first()?,
            None => {
                if !wireless.is_empty() && !SKIPPED.swap(true, Ordering::Relaxed) {
                    log::info!("Horizon: no DualSense output over Bluetooth on this system");
                }
                return None;
            }
        };
        let transport = match info.bus_type() {
            BusType::Bluetooth => Transport::Bluetooth,
            _ => Transport::Usb,
        };
        Some(info.open_device(api).map(|device| {
            let mut firmware = [0; 64];
            firmware[0] = 0x20;
            let version = match device.get_feature_report(&mut firmware) {
                Ok(n) if n >= 46 => Some(u16::from_le_bytes([firmware[44], firmware[45]])),
                _ => None,
            };
            let vibration = Vibration::of(info.product_id(), version);
            DualSense {
                device,
                transport,
                vibration,
                seq: 0,
            }
        }))
    }

    pub fn transport(&self) -> Transport {
        self.transport
    }

    pub fn write(&mut self, out: &Output) -> HidResult<()> {
        match self.transport {
            Transport::Usb => self.device.write(&out.usb(self.vibration))?,
            Transport::Bluetooth => {
                let report = out.bluetooth(self.vibration, self.seq);
                self.seq = (self.seq + 1) & 0x0f;
                self.device.write(&report)?
            }
        };
        Ok(())
    }

    /// An input report (USB 0x01, Bluetooth 0x31), waiting up to `millis` (-1: forever).
    pub fn read(&self, buf: &mut [u8], millis: i32) -> HidResult<usize> {
        self.device.read_timeout(buf, millis)
    }
}

/// What the pad should show while nothing else is asked: the triggers' effects (left, right),
/// the lightbar and the player LEDs (`None`: the pad's own).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct State {
    pub triggers: [TriggerEffect; 2],
    pub lightbar: Option<[u8; 3]>,
    pub player_leds: Option<u8>,
}

impl Default for State {
    fn default() -> Self {
        State {
            triggers: [TRIGGER_OFF; 2],
            lightbar: None,
            player_leds: None,
        }
    }
}

/// A vibration: the motors' levels (left, right), each for a while, in order.
pub type Rumble = Vec<([u8; 2], Duration)>;

// On iOS no thread reads the queue (the Link never opens); the variants stay so the
// Link's API is the same everywhere.
#[cfg_attr(target_os = "ios", allow(dead_code))]
enum Message {
    State(State),
    /// And when the game sent it.
    Rumble(Rumble, Instant),
    Scan,
}

/// The writer opens whichever DualSense it finds, so any two may have the same one.
#[cfg(not(target_os = "ios"))]
pub(crate) static WORKERS: Workers<()> = Workers::new(|(), ()| true);

/// The output thread. Dropping it doesn't wait: the thread frees the triggers, stops the motors
/// and ends by itself, and the next one starts after it. On iOS there is none (no hidapi backend)
/// and the Link stays closed.
pub struct Link {
    tx: Option<Sender<Message>>,
    /// 0: no pad open, else 1 + the transport.
    open: Arc<AtomicU8>,
    #[cfg(not(target_os = "ios"))]
    stop: Arc<AtomicBool>,
}

impl Link {
    /// Start the thread and look for a DualSense. Where the output is turned off
    /// ([`crate::output_allowed`]) no thread starts and the Link stays closed.
    #[cfg(not(target_os = "ios"))]
    pub fn start() -> Link {
        if !crate::output_allowed() {
            return Link::closed();
        }
        Link::spawn(|open, stop, rx| Writer::new(open, stop).run(rx))
    }

    /// Run `writer` on a thread of its own, once no worker told to stop still has the pad.
    #[cfg(not(target_os = "ios"))]
    fn spawn(
        writer: impl FnOnce(Arc<AtomicU8>, Arc<AtomicBool>, mpsc::Receiver<Message>) + Send + 'static,
    ) -> Link {
        let (tx, rx) = mpsc::channel();
        let open = Arc::new(AtomicU8::new(0));
        let shown = open.clone();
        let worker = WORKERS.add(());
        let stop = worker.stop.clone();
        let started = std::thread::Builder::new()
            .name("dualsense".into())
            .spawn(move || {
                worker.wait_turn();
                writer(shown, worker.stop.clone(), rx);
            });
        if let Err(e) = started {
            log::warn!("Horizon: DualSense output: {e}");
        }
        Link {
            tx: Some(tx),
            open,
            stop,
        }
    }

    /// No output on iOS: hidapi has no backend there. The Link never opens.
    #[cfg(target_os = "ios")]
    pub fn start() -> Link {
        Link::closed()
    }

    /// A Link with no thread: it never opens a pad, and what it is told goes nowhere.
    fn closed() -> Link {
        Link {
            tx: None,
            open: Arc::new(AtomicU8::new(0)),
            #[cfg(not(target_os = "ios"))]
            stop: Arc::default(),
        }
    }

    /// The pad's transport while one is open and taking reports.
    pub fn open(&self) -> Option<Transport> {
        match self.open.load(Ordering::Relaxed) {
            1 => Some(Transport::Usb),
            2 => Some(Transport::Bluetooth),
            _ => None,
        }
    }

    /// Look for the pad again (a controller connected).
    pub fn scan(&self) {
        self.send(Message::Scan);
    }

    /// What the pad shows from now on; sent again whenever it reconnects.
    pub fn set(&self, state: State) {
        self.send(Message::State(state));
    }

    /// Play a vibration, replacing the one playing.
    pub fn rumble(&self, rumble: Rumble) {
        self.send(Message::Rumble(rumble, Instant::now()));
    }

    fn send(&self, message: Message) {
        if let Some(tx) = &self.tx {
            let _ = tx.send(message);
        }
    }
}

#[cfg(not(target_os = "ios"))]
impl Drop for Link {
    fn drop(&mut self) {
        // The channel closes after this, which wakes the thread.
        WORKERS.stop(&self.stop);
    }
}

/// Looks for the pad this many more times, a second apart, after a scan finds nothing (its
/// hidraw node may appear after the controller does).
#[cfg(not(target_os = "ios"))]
const SCAN_TRIES: u32 = 5;

#[cfg(not(target_os = "ios"))]
struct Writer {
    api: Option<HidApi>,
    pad: Option<Box<dyn Handle>>,
    open: Arc<AtomicU8>,
    /// The Link was dropped: release the pad and end.
    stop: Arc<AtomicBool>,
    state: State,
    /// What the pad was last sent; `None` after (re)opening.
    sent: Option<(State, [u8; 2])>,
    /// Whether the lights may be set: over Bluetooth, not before the pad's connection
    /// animation is over, or it paints over them.
    lights: Lights,
    rumble: Rumble,
    /// When the vibration's current step ends.
    step_end: Option<Instant>,
    retry_budget: RetryBudget,
    scans_left: u32,
    next_scan: Instant,
}

#[cfg(not(target_os = "ios"))]
#[derive(Clone, Copy, Debug, PartialEq)]
enum Lights {
    /// Over Bluetooth, until the pad's clock says its animation is over (or this long after
    /// opening, when it sends no clock).
    Waiting(Instant),
    /// They may be set, after the reset report that hands them to the host.
    Ready,
    Reset,
}

/// The pad's sensor clock once its Bluetooth connection animation is over (SDL_hidapi_ps5.c's
/// `HIDAPI_DriverPS5_CheckPendingLEDReset`).
#[cfg(not(target_os = "ios"))]
const ANIMATION_OVER: u32 = 10_200_000;

/// The sensor clock of a Bluetooth input report 0x31: its state block starts at byte 2 and
/// holds the clock at 27..31, little-endian (SDL's `PS5StatePacketCommon_t`, the kernel's
/// `dualsense_input_report`).
#[cfg(not(target_os = "ios"))]
fn bluetooth_clock(report: &[u8]) -> Option<u32> {
    match report {
        [0x31, _, state @ ..] if state.len() >= 31 => {
            Some(u32::from_le_bytes(state[27..31].try_into().ok()?))
        }
        _ => None,
    }
}

/// What the writer needs from an open pad. It is a trait so the state machine can be tested
/// without hardware: hidapi's Windows back end can crash inside `hid_write` once the device is
/// gone, so every failure has to drop the handle.
#[cfg(not(target_os = "ios"))]
trait Handle: Send {
    fn write(&mut self, out: &Output) -> HidResult<()>;
    fn read(&self, buf: &mut [u8], millis: i32) -> HidResult<usize>;
}

#[cfg(not(target_os = "ios"))]
impl Handle for DualSense {
    fn write(&mut self, out: &Output) -> HidResult<()> {
        DualSense::write(self, out)
    }

    fn read(&self, buf: &mut [u8], millis: i32) -> HidResult<usize> {
        DualSense::read(self, buf, millis)
    }
}

#[cfg(not(target_os = "ios"))]
impl Writer {
    fn new(open: Arc<AtomicU8>, stop: Arc<AtomicBool>) -> Self {
        Writer {
            api: None,
            pad: None,
            open,
            stop,
            state: State::default(),
            sent: None,
            lights: Lights::Ready,
            rumble: Vec::new(),
            step_end: None,
            retry_budget: RetryBudget::default(),
            scans_left: 1,
            next_scan: Instant::now(),
        }
    }

    fn run(mut self, rx: mpsc::Receiver<Message>) {
        while !self.stop.load(Ordering::Relaxed) {
            let now = Instant::now();
            if self.pad.is_none() && self.scans_left > 0 && now >= self.next_scan {
                self.scan();
            }
            let waiting = matches!(self.lights, Lights::Waiting(_)) && self.pad.is_some();
            let wake = [
                self.step_end,
                (self.pad.is_none() && self.scans_left > 0).then_some(self.next_scan),
                waiting.then(|| now + Duration::from_millis(250)),
            ]
            .into_iter()
            .flatten()
            .min();
            let message = match wake {
                Some(at) => rx.recv_timeout(at.saturating_duration_since(now)),
                None => rx.recv().map_err(|_| RecvTimeoutError::Disconnected),
            };
            // Not what was queued before the Link went.
            if self.stop.load(Ordering::Relaxed) {
                break;
            }
            match message {
                Ok(Message::State(state)) => self.state = state,
                Ok(Message::Rumble(rumble, sent)) => {
                    // One from before the pad hung no longer belongs to anything.
                    self.rumble = if sent.elapsed() < RUMBLE_WAIT {
                        rumble
                    } else {
                        Vec::new()
                    };
                    self.rumble.reverse();
                    self.step_end = None;
                }
                Ok(Message::Scan) => {
                    self.retry_budget.reset();
                    // A pad that was unplugged while idle fails to read.
                    if self.pad.is_some() {
                        self.probe();
                    }
                    if self.pad.is_none() {
                        self.scans_left = SCAN_TRIES;
                        self.next_scan = Instant::now();
                    }
                    continue;
                }
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => break,
            }
            self.watch_animation();
            self.advance_rumble();
            self.flush();
        }
        if self.pad.is_some() && self.probe() {
            // The lights go back to a host's defaults, if the pad still shows others.
            let shown = self.sent.map(|(state, _)| state).unwrap_or_default();
            let release = Output {
                lightbar: shown.lightbar.map(|_| DEFAULT_LIGHTBAR),
                player_leds: shown.player_leds.map(|_| PLAYER_1),
                ..Output::release()
            };
            if let Some(pad) = self.pad.as_mut() {
                let _ = pad.write(&release);
            }
        }
    }

    fn scan(&mut self) {
        self.scans_left -= 1;
        self.next_scan = Instant::now() + RETRY_INTERVAL;
        let api = match self.api.as_mut() {
            Some(api) => api.refresh_devices().map(|()| &*api),
            None => HidApi::new().map(|api| &*self.api.insert(api)),
        };
        let found = match api {
            Ok(api) => DualSense::open(api),
            Err(e) => {
                log::warn!("Horizon: DualSense output: {e}");
                None
            }
        };
        match found {
            Some(Ok(pad)) => {
                log::info!("DualSense output over {:?}", pad.transport());
                self.open
                    .store(1 + pad.transport() as u8, Ordering::Relaxed);
                self.lights = match pad.transport() {
                    Transport::Usb => Lights::Ready,
                    Transport::Bluetooth => {
                        Lights::Waiting(Instant::now() + Duration::from_secs(1))
                    }
                };
                self.pad = Some(Box::new(pad));
                self.retry_budget.opened(Instant::now());
                self.sent = None;
                self.scans_left = 0;
                self.flush();
            }
            Some(Err(e)) => {
                // No access (Linux without a udev rule): vibration stays with gilrs.
                log::info!("Horizon: the DualSense can't be opened for output: {e}");
                self.scans_left = 0;
            }
            None => {}
        }
    }

    /// Over Bluetooth, read the pad's clock until its connection animation is over.
    fn watch_animation(&mut self) {
        let (Lights::Waiting(deadline), Some(pad)) = (self.lights, self.pad.as_ref()) else {
            return;
        };
        let mut buf = [0; 80];
        let mut clock = None;
        let mut failed = None;
        loop {
            match pad.read(&mut buf, 0) {
                Ok(0) => break,
                Ok(n) => clock = bluetooth_clock(&buf[..n]).or(clock),
                Err(e) => {
                    failed = Some(e.to_string());
                    break;
                }
            }
        }
        if let Some(why) = failed {
            self.lost(&why);
            return;
        }
        let over = match clock {
            Some(clock) => clock >= ANIMATION_OVER,
            // No full report to read the clock from: as SDL, take it as over.
            None => Instant::now() >= deadline,
        };
        if over {
            self.lights = Lights::Ready;
        }
    }

    /// Move to the vibration's next step once this one is over.
    fn advance_rumble(&mut self) {
        let now = Instant::now();
        match self.step_end {
            Some(end) if end > now => return,
            Some(_) => {
                self.rumble.pop();
            }
            None => {}
        }
        self.step_end = self.rumble.last().map(|&(_, length)| now + length);
    }

    /// Send what changed; a failed write means the pad is gone.
    fn flush(&mut self) {
        if self.pad.is_none() {
            return;
        }
        let motors = self.rumble.last().map_or([0, 0], |(m, _)| *m);
        let mut state = self.state;
        if matches!(self.lights, Lights::Waiting(_)) {
            state.lightbar = None;
            state.player_leds = None;
        }
        let sent = self.sent;
        if sent == Some((state, motors)) {
            return;
        }
        // Every report carries the motors: one without them stops the rumble.
        let mut first = Output {
            rumble: motors,
            ..Output::default()
        };
        if sent.is_none() {
            first.full_power = true;
        }
        let lit = state.lightbar.is_some() || state.player_leds.is_some();
        if lit && self.lights == Lights::Ready {
            first.release_leds = true;
            self.lights = Lights::Reset;
        }
        // The reset goes alone, before any colour (hid-playstation.c).
        if (first.full_power || first.release_leds) && !self.write(&first) {
            return;
        }
        let mut out = Output {
            rumble: motors,
            ..Output::default()
        };
        let old = sent.map(|(s, _)| s);
        if old.is_none_or(|s| s.triggers != state.triggers) {
            out.left_trigger = Some(state.triggers[0]);
            out.right_trigger = Some(state.triggers[1]);
        }
        // One no longer asked for goes back to a host's default, once.
        let old = old.unwrap_or_default();
        if old.lightbar != state.lightbar {
            out.lightbar = state.lightbar.or(Some(DEFAULT_LIGHTBAR));
        }
        if old.player_leds != state.player_leds {
            out.player_leds = state.player_leds.or(Some(PLAYER_1));
        }
        if self.write(&out) {
            self.sent = Some((state, motors));
        }
    }

    /// Whether the pad still answers. hidapi's Windows back end can crash inside `hid_write`
    /// once the device has gone (Bluetooth sleep, unplug), so a write reads first; a failed
    /// read drops the handle and the thread looks for the pad again.
    fn probe(&mut self) -> bool {
        let Some(pad) = self.pad.as_ref() else {
            return false;
        };
        let mut buf = [0; 80];
        let failed = match pad.read(&mut buf, 0) {
            Ok(_) => None,
            Err(e) => Some(e.to_string()),
        };
        match failed {
            Some(why) => {
                self.lost(&why);
                false
            }
            None => true,
        }
    }

    /// Write a report, dropping the pad on any hidapi error: a handle that failed is never
    /// written through again.
    fn write(&mut self, out: &Output) -> bool {
        if !self.probe() {
            return false;
        }
        let result = match self.pad.as_mut() {
            Some(pad) => pad.write(out),
            None => return false,
        };
        match result {
            Ok(()) => true,
            Err(e) => {
                self.lost(&e.to_string());
                false
            }
        }
    }

    /// Drop a handle that hidapi failed on, and look for the pad again: one that slept or was
    /// unplugged may come back. Nothing is written through the old handle.
    fn lost(&mut self, why: &str) {
        log::info!("DualSense output closed: {why}");
        self.pad = None;
        self.sent = None;
        self.lights = Lights::Ready;
        self.open.store(0, Ordering::Relaxed);
        let now = Instant::now();
        if let Some(next_scan) = self.retry_budget.reopen_at(now, Duration::ZERO) {
            self.scans_left = SCAN_TRIES;
            self.next_scan = next_scan;
        } else {
            self.scans_left = 0;
            log::warn!(
                "Horizon: the DualSense opens for output and fails at once; \
                 it is left alone until a controller comes or goes"
            );
        }
    }
}

#[cfg(all(test, not(target_os = "ios")))]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    /// A pad whose reads and writes can fail, so the writer's state machine runs without
    /// hardware (the crash itself is inside hidapi's C on Windows).
    struct FakePad {
        writes: Arc<AtomicUsize>,
        reads: Arc<AtomicUsize>,
        read_fails: bool,
        write_fails: bool,
    }

    impl Handle for FakePad {
        fn write(&mut self, _out: &Output) -> HidResult<()> {
            self.writes.fetch_add(1, Ordering::Relaxed);
            if self.write_fails {
                Err(hidapi::HidError::HidApiError {
                    message: "gone".into(),
                })
            } else {
                Ok(())
            }
        }

        fn read(&self, _buf: &mut [u8], _millis: i32) -> HidResult<usize> {
            self.reads.fetch_add(1, Ordering::Relaxed);
            if self.read_fails {
                Err(hidapi::HidError::HidApiError {
                    message: "gone".into(),
                })
            } else {
                Ok(0)
            }
        }
    }

    fn writer(
        open: &Arc<AtomicU8>,
        read_fails: bool,
        write_fails: bool,
    ) -> (Writer, Arc<AtomicUsize>, Arc<AtomicUsize>) {
        let writes = Arc::new(AtomicUsize::new(0));
        let reads = Arc::new(AtomicUsize::new(0));
        let mut writer = Writer::new(open.clone(), Arc::default());
        writer.pad = Some(Box::new(FakePad {
            writes: writes.clone(),
            reads: reads.clone(),
            read_fails,
            write_fails,
        }));
        (writer, writes, reads)
    }

    #[test]
    fn a_failed_read_drops_the_pad_without_writing() {
        let open = Arc::new(AtomicU8::new(1));
        let (mut writer, writes, reads) = writer(&open, true, false);
        writer.flush();
        assert_eq!(reads.load(Ordering::Relaxed), 1);
        assert_eq!(writes.load(Ordering::Relaxed), 0);
        assert!(writer.pad.is_none());
        assert_eq!(open.load(Ordering::Relaxed), 0);
        assert_eq!(writer.scans_left, SCAN_TRIES);
    }

    #[test]
    fn a_failed_write_drops_the_pad_and_schedules_a_rescan() {
        let open = Arc::new(AtomicU8::new(1));
        let (mut writer, writes, _) = writer(&open, false, true);
        let opened_at = Instant::now();
        writer.retry_budget.opened(opened_at);
        writer.flush();
        assert_eq!(writes.load(Ordering::Relaxed), 1);
        assert!(writer.pad.is_none());
        assert_eq!(open.load(Ordering::Relaxed), 0);
        assert!(writer.sent.is_none());
        assert_eq!(writer.scans_left, SCAN_TRIES);
        assert!(writer.next_scan >= opened_at + RETRY_INTERVAL);
        // The handle that failed is not written through again.
        writer.flush();
        assert_eq!(writes.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn a_live_pad_stays_open() {
        let open = Arc::new(AtomicU8::new(1));
        let (mut writer, writes, _) = writer(&open, false, false);
        writer.flush();
        assert_eq!(writes.load(Ordering::Relaxed), 2);
        assert!(writer.pad.is_some());
        assert!(writer.sent.is_some());
        assert_eq!(open.load(Ordering::Relaxed), 1);
    }

    /// A pad whose writes hang until `release` is dropped, as a stalled Windows call does.
    struct StuckPad {
        name: &'static str,
        entered: mpsc::Sender<()>,
        release: mpsc::Receiver<()>,
        written: mpsc::Sender<(&'static str, Output)>,
    }

    impl Handle for StuckPad {
        fn write(&mut self, out: &Output) -> HidResult<()> {
            let _ = self.entered.send(());
            let _ = self.release.recv_timeout(Duration::from_secs(20));
            let _ = self.written.send((self.name, *out));
            Ok(())
        }

        fn read(&self, _buf: &mut [u8], _millis: i32) -> HidResult<usize> {
            Ok(0)
        }
    }

    /// Dropping a Link whose pad hangs doesn't wait for it. The next Link writes nothing until the
    /// hanging write is through and the pad was released.
    #[test]
    fn a_stuck_pad_does_not_hold_up_the_game() {
        let (entered, entries) = mpsc::channel();
        let (written, writes) = mpsc::channel();
        let link = |name| {
            let (release, wait) = mpsc::channel();
            let pad = StuckPad {
                name,
                entered: entered.clone(),
                release: wait,
                written: written.clone(),
            };
            let link = Link::spawn(move |open, stop, rx| {
                let mut writer = Writer::new(open, stop);
                writer.pad = Some(Box::new(pad));
                writer.run(rx);
            });
            (link, release)
        };
        let soon = Duration::from_secs(5);
        let long = Duration::from_secs(60);

        let (stuck, release) = link("stuck");
        stuck.rumble(vec![([200, 100], long)]);
        entries.recv_timeout(soon).unwrap();
        // Still queued when the Link goes: never played.
        stuck.rumble(vec![([1, 1], long)]);
        let dropped = Instant::now();
        drop(stuck);
        crate::finish(Duration::from_millis(20));
        assert!(dropped.elapsed() < soon, "the game waited for the pad");

        let (next, go) = link("next");
        drop(go);
        next.rumble(vec![([30, 40], long)]);
        assert!(
            writes.recv_timeout(Duration::from_millis(100)).is_err(),
            "written to a pad another worker still has"
        );

        drop(release);
        let mut old = Vec::new();
        let first = loop {
            match writes.recv_timeout(soon).unwrap() {
                ("stuck", out) => old.push(out),
                (_, out) => break out,
            }
        };
        assert_eq!(first.rumble, [30, 40]);
        let last = old.pop().unwrap();
        assert_eq!(last.rumble, [0, 0]);
        assert_eq!(last.left_trigger, Some(TRIGGER_OFF));
        assert_eq!(last.right_trigger, Some(TRIGGER_OFF));
        assert!(old.iter().all(|out| out.rumble == [200, 100]));
    }

    /// Turning the lights off puts the pad's own back at once, and only once: not again with the
    /// next report, nor when the pad is let go. Lights still on go back when it is let go.
    #[test]
    fn lights_no_longer_asked_for_go_back_to_the_default() {
        struct Recorder(mpsc::Sender<Output>);
        impl Handle for Recorder {
            fn write(&mut self, out: &Output) -> HidResult<()> {
                let _ = self.0.send(*out);
                Ok(())
            }
            fn read(&self, _buf: &mut [u8], _millis: i32) -> HidResult<usize> {
                Ok(0)
            }
        }
        let on = State {
            lightbar: Some([200, 0, 0]),
            player_leds: Some(0b01010),
            ..State::default()
        };
        let lights = |states: &[State]| {
            let (sent, reports) = mpsc::channel();
            let mut writer = Writer::new(Arc::default(), Arc::default());
            writer.pad = Some(Box::new(Recorder(sent)));
            for state in states {
                writer.state = *state;
                writer.flush();
            }
            // The channel is closed, so this only lets the pad go.
            let (link, messages) = mpsc::channel();
            drop(link);
            writer.run(messages);
            let lit = |out: Output| Some((out.lightbar?, out.player_leds?));
            reports.iter().filter_map(lit).collect::<Vec<_>>()
        };
        let shown = ([200, 0, 0], 0b01010);
        let default = (DEFAULT_LIGHTBAR, PLAYER_1);
        let off = State::default();
        let still_off = State {
            triggers: [[1; 11], TRIGGER_OFF],
            ..off
        };
        assert_eq!(lights(&[on, off, still_off]), [shown, default]);
        assert_eq!(lights(&[on]), [shown, default]);
        assert_eq!(lights(&[off]), []);
    }

    #[test]
    fn bluetooth_clock_offset() {
        let mut report = [0; 78];
        report[0] = 0x31;
        report[2 + 27..2 + 31].copy_from_slice(&ANIMATION_OVER.to_le_bytes());
        assert_eq!(bluetooth_clock(&report), Some(10_200_000));
        // The simple report, or a USB one, has no clock here.
        report[0] = 0x01;
        assert_eq!(bluetooth_clock(&report), None);
        assert_eq!(bluetooth_clock(&[0x31, 0, 0]), None);
    }
}
