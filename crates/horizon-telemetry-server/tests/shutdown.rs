//! Stopping the service: what a service manager or `docker stop` sends lets the requests in flight
//! finish, and the process then ends by itself.
#![cfg(unix)]

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::os::unix::process::ExitStatusExt;
use std::path::PathBuf;
use std::process::{Child, Command, ExitStatus, Stdio};
use std::time::{Duration, Instant};

/// A batch upload (`POST /v1/batch`) whose body isn't a batch: refused once it is read whole.
const REQUEST: &str = "POST /v1/batch HTTP/1.1\r\nHost: localhost\r\nContent-Encoding: zstd\r\n\
                       Content-Length: 4\r\nExpect: 100-continue\r\nConnection: close\r\n\r\nnope";

/// The running service and the folder its files are in: both gone when the test is done with it.
struct Service {
    child: Child,
    addr: SocketAddr,
    dir: PathBuf,
}

impl Drop for Service {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

/// The service on a free local port, with nothing of the caller's environment and its files in a
/// folder of its own.
fn start(name: &str) -> Service {
    let dir = std::env::temp_dir().join(format!(
        "horizon-telemetry-server-stop-{name}-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let port = TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let child = Command::new(env!("CARGO_BIN_EXE_horizon-telemetry-server"))
        .env_clear()
        .env("HOST", "127.0.0.1")
        .env("PORT", port.to_string())
        .env("TMPDIR", &dir)
        .env("HORIZON_TELEMETRY_DB", dir.join("telemetry.sqlite3"))
        .env("HORIZON_TELEMETRY_OFFICIAL_SERVER", "off")
        .current_dir(&dir)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let addr = SocketAddr::from(([127, 0, 0, 1], port));
    Service { child, addr, dir }
}

/// One request's answer, the connection closed after it.
fn answer(addr: SocketAddr, request: &str) -> std::io::Result<String> {
    let mut stream = TcpStream::connect(addr)?;
    stream.set_read_timeout(Some(Duration::from_secs(10)))?;
    stream.write_all(request.as_bytes())?;
    let mut answer = String::new();
    stream.read_to_string(&mut answer)?;
    Ok(answer)
}

fn wait_until_serving(service: &mut Service) {
    let until = Instant::now() + Duration::from_secs(30);
    let health = "GET /healthz HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n";
    while !answer(service.addr, health).is_ok_and(|a| a.starts_with("HTTP/1.1 200")) {
        assert_eq!(service.child.try_wait().unwrap(), None, "it stopped");
        assert!(Instant::now() < until, "it never answered");
        std::thread::sleep(Duration::from_millis(20));
    }
}

fn exit_within(service: &mut Service, limit: Duration) -> Option<ExitStatus> {
    let until = Instant::now() + limit;
    loop {
        if let Some(status) = service.child.try_wait().unwrap() {
            return Some(status);
        }
        if Instant::now() >= until {
            return None;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
}

#[test]
fn a_stop_signal_lets_the_request_in_flight_finish_then_the_service_exits() {
    // SIGTERM: a service stop, `docker stop`. SIGHUP: the terminal closing. SIGINT: Ctrl-C.
    for signal in ["TERM", "HUP", "INT"] {
        let mut service = start(signal);
        wait_until_serving(&mut service);

        // A request the service is reading when the signal arrives: it has asked for the body
        // (`100 Continue`), and the body's last byte comes after the signal.
        let mut stream = TcpStream::connect(service.addr).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(10)))
            .unwrap();
        let (sent, rest) = REQUEST.split_at(REQUEST.len() - 1);
        stream.write_all(sent.as_bytes()).unwrap();
        let mut asked = Vec::new();
        while !asked.ends_with(b"\r\n\r\n") {
            let mut byte = [0];
            stream.read_exact(&mut byte).unwrap();
            asked.push(byte[0]);
        }
        assert!(asked.starts_with(b"HTTP/1.1 100"), "{asked:?}");
        let killed = Command::new("kill")
            .arg(format!("-{signal}"))
            .arg(service.child.id().to_string())
            .status()
            .unwrap();
        assert!(killed.success(), "kill -{signal}");
        // Long enough for the signal to have ended a process that doesn't handle it.
        std::thread::sleep(Duration::from_millis(200));
        let mut answer = String::new();
        let finished = stream
            .write_all(rest.as_bytes())
            .and_then(|()| stream.read_to_string(&mut answer));
        assert!(
            finished.is_ok() && answer.starts_with("HTTP/1.1 400"),
            "SIG{signal} cut the request off: {finished:?} {answer:?}"
        );
        let status = exit_within(&mut service, Duration::from_secs(20))
            .unwrap_or_else(|| panic!("still running 20 s after SIG{signal}"));
        assert_eq!(
            (status.code(), status.signal()),
            (Some(0), None),
            "SIG{signal} should end the service by its own exit"
        );
    }
}

#[test]
fn a_request_that_never_finishes_does_not_hold_the_stop() {
    let mut service = start("stuck");
    wait_until_serving(&mut service);
    let mut stream = TcpStream::connect(service.addr).unwrap();
    stream
        .write_all(&REQUEST.as_bytes()[..REQUEST.len() - 1])
        .unwrap();
    stream.read_exact(&mut [0; 1]).unwrap();
    let pid = service.child.id().to_string();
    let killed = Command::new("kill").args(["-TERM", &pid]).status().unwrap();
    assert!(killed.success());
    let status = exit_within(&mut service, Duration::from_secs(20));
    assert_eq!(status.and_then(|s| s.code()), Some(0), "{status:?}");
}
