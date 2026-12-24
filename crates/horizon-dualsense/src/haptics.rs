//! HD haptics: on USB the DualSense is also a four-channel 48 kHz audio device, whose channels 3
//! and 4 drive the left and right voice-coil actuators (1 and 2 are its speaker and headset).
//! Vibrations are synthesized as waveforms on those two channels; the first two stay silent.
//! Over Bluetooth there is no audio device, and the motors' emulation is used instead.
use crate::workers::Workers;
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use std::collections::VecDeque;
use std::f32::consts::TAU;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::time::Duration;

const RATE: u32 = 48_000;
/// The frequencies the heavy and light parts of a vibration play at.
pub const HEAVY_HZ: f32 = 80.0;
pub const LIGHT_HZ: f32 = 200.0;
/// Fades between steps, so a level change doesn't click.
const RAMP: f32 = 0.004;

/// The queued samples (left, right actuator).
type Queue = Arc<Mutex<VecDeque<[f32; 2]>>>;

/// Two of them would find the same pad's audio device.
pub(crate) static WORKERS: Workers<()> = Workers::new(|(), ()| true);

/// The pad's audio output, playing the queued samples.
///
/// A thread of its own holds cpal's stream: CoreAudio's is not `Send`, and a `Game`, which holds its
/// pads, has to be, since regions move server games between threads. The audio driver can hold up
/// opening and closing the device, so the game waits for neither: dropping this only tells the
/// thread to let the device go, and the next one opens it after that.
pub struct Haptics {
    queue: Queue,
    open: Arc<AtomicBool>,
    stop: Arc<AtomicBool>,
    /// The thread waits on its other end until this drops.
    _held: mpsc::Sender<()>,
}

impl Drop for Haptics {
    fn drop(&mut self) {
        // The sender drops after this, which wakes the thread.
        WORKERS.stop(&self.stop);
    }
}

impl Haptics {
    /// Look for the DualSense's audio device, one with its four channels (USB).
    pub fn start() -> Haptics {
        Self::spawn(Self::open_stream)
    }

    /// Hold what `open_stream` opens on a thread of its own, once no thread told to stop still
    /// has the device.
    fn spawn<S>(open_stream: impl FnOnce(Queue) -> Option<S> + Send + 'static) -> Haptics {
        let queue = Queue::default();
        let source = queue.clone();
        let open = Arc::new(AtomicBool::new(false));
        let opened = open.clone();
        let (held, let_go) = mpsc::channel::<()>();
        let worker = WORKERS.add(());
        let stop = worker.stop.clone();
        let started = std::thread::Builder::new()
            .name("DualSense haptics".into())
            .spawn(move || {
                worker.wait_turn();
                if worker.stop.load(Ordering::Relaxed) {
                    return;
                }
                if let Some(stream) = open_stream(source) {
                    opened.store(true, Ordering::Relaxed);
                    let _ = let_go.recv();
                    drop(stream);
                }
            });
        if let Err(e) = started {
            log::warn!("Horizon: DualSense haptics: {e}");
        }
        Haptics {
            queue,
            open,
            stop,
            _held: held,
        }
    }

    /// Whether the device is open: until then vibrations go to the motors.
    pub fn is_open(&self) -> bool {
        self.open.load(Ordering::Relaxed)
    }

    fn open_stream(source: Queue) -> Option<cpal::Stream> {
        let host = cpal::default_host();
        let device = host.output_devices().ok()?.find(is_dualsense)?;
        let config = cpal::StreamConfig {
            channels: 4,
            sample_rate: cpal::SampleRate(RATE),
            buffer_size: cpal::BufferSize::Default,
        };
        let stream = device
            .build_output_stream(
                &config,
                move |data: &mut [f32], _| {
                    let mut queue = source.lock().unwrap_or_else(|e| e.into_inner());
                    for frame in data.chunks_mut(4) {
                        let [left, right] = queue.pop_front().unwrap_or_default();
                        frame.copy_from_slice(&[0.0, 0.0, left, right]);
                    }
                },
                |e| log::debug!("DualSense haptics: {e}"),
                None,
            )
            .map_err(|e| log::info!("Horizon: DualSense haptics unavailable: {e}"))
            .ok()?;
        stream.play().ok()?;
        log::info!("DualSense HD haptics through its audio device");
        Some(stream)
    }

    /// Play a vibration (heavy and light levels, 0..1, each for a while), replacing the one
    /// playing.
    pub fn play(&self, steps: &[(f32, f32, Duration)]) {
        let samples = waveform(steps);
        let mut queue = self.queue.lock().unwrap_or_else(|e| e.into_inner());
        queue.clear();
        queue.extend(samples.into_iter().map(|v| [v, v]));
    }

    /// Stop at once.
    pub fn stop(&self) {
        self.queue.lock().unwrap_or_else(|e| e.into_inner()).clear();
    }
}

fn is_dualsense(device: &cpal::Device) -> bool {
    device.name().is_ok_and(|n| is_dualsense_name(&n))
        && device.supported_output_configs().is_ok_and(|mut configs| {
            configs.any(|c| {
                c.channels() >= 4
                    && c.min_sample_rate().0 <= RATE
                    && c.max_sample_rate().0 >= RATE
                    && c.sample_format() == cpal::SampleFormat::F32
            })
        })
}

/// "DualSense Wireless Controller" on macOS; on Windows the endpoint is often just "Speakers
/// (Wireless Controller)" (DS5Windows' and dse-haptics' setup notes), a name the DualShock 4's
/// two-channel headset output shares, which the four channels rule out; ALSA names the card
/// "Controller".
fn is_dualsense_name(name: &str) -> bool {
    name.contains("DualSense")
        || name.contains("Wireless Controller")
        || name.contains("CARD=Controller")
}

/// The samples of a vibration: the heavy and light tones at each step's levels, with short
/// ramps between steps and to silence at the end.
pub fn waveform(steps: &[(f32, f32, Duration)]) -> Vec<f32> {
    let ramp = (RAMP * RATE as f32) as usize;
    let mut out = Vec::new();
    let mut level = [0.0f32; 2];
    let mut t = 0usize;
    for &(heavy, light, length) in steps.iter().chain(&[(0.0, 0.0, Duration::ZERO)]) {
        let target = [heavy.clamp(0.0, 1.0), light.clamp(0.0, 1.0)];
        let from = level;
        let n = (length.as_secs_f32() * RATE as f32) as usize;
        for i in 0..n.max(ramp) {
            let k = (i as f32 / ramp as f32).min(1.0);
            level = [0, 1].map(|j| from[j] + (target[j] - from[j]) * k);
            let time = t as f32 / RATE as f32;
            let v =
                level[0] * (TAU * HEAVY_HZ * time).sin() + level[1] * (TAU * LIGHT_HZ * time).sin();
            out.push(v.clamp(-1.0, 1.0));
            t += 1;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    /// An audio driver that hangs while the device opens holds up neither the start, nor the
    /// close, nor quitting, and the next output leaves the device alone until it is let go.
    #[test]
    fn a_stuck_audio_driver_does_not_hold_up_the_game() {
        let soon = Duration::from_secs(5);
        let (entered, entries) = mpsc::channel();
        let output = |name: &'static str| {
            let entered = entered.clone();
            let (release, wait) = mpsc::channel::<()>();
            let haptics = Haptics::spawn(move |_| {
                let _ = entered.send(name);
                let _ = wait.recv_timeout(Duration::from_secs(20));
                Some(())
            });
            (haptics, release)
        };
        let started = Instant::now();
        let (stuck, release) = output("stuck");
        assert_eq!(entries.recv_timeout(soon), Ok("stuck"));
        assert!(!stuck.is_open());
        drop(stuck);
        crate::finish(Duration::from_millis(20));
        assert!(started.elapsed() < soon, "the game waited for the driver");

        let (next, go) = output("next");
        drop(go);
        assert!(
            entries.recv_timeout(Duration::from_millis(100)).is_err(),
            "opened a device another thread still has"
        );
        drop(release);
        assert_eq!(entries.recv_timeout(soon), Ok("next"));
        while !next.is_open() {
            assert!(started.elapsed() < soon * 4, "never opened");
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    #[test]
    fn device_names() {
        assert!(is_dualsense_name("DualSense Wireless Controller"));
        assert!(is_dualsense_name("Speakers (Wireless Controller)"));
        assert!(is_dualsense_name(
            "Speakers (2- DualSense Wireless Controller)"
        ));
        assert!(is_dualsense_name("plughw:CARD=Controller,DEV=0"));
        assert!(!is_dualsense_name("MacBook Pro Speakers"));
        assert!(!is_dualsense_name("hw:CARD=PCH,DEV=0"));
    }

    #[test]
    fn waveform_follows_the_steps() {
        let w = waveform(&[(1.0, 0.0, Duration::from_millis(100))]);
        // The step, then the ramp down.
        assert_eq!(w.len(), 4800 + 192);
        // Starts silent, reaches full strength, ends silent.
        assert_eq!(w[0], 0.0);
        let peak = w[1000..4800].iter().fold(0.0f32, |m, v| m.max(v.abs()));
        assert!(peak > 0.99, "{peak}");
        assert!(w.last().unwrap().abs() < 0.01);
        assert!(w.iter().all(|v| v.abs() <= 1.0));
        assert!(waveform(&[]).iter().all(|v| *v == 0.0));
    }
}
