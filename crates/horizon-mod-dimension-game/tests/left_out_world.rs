//! A world saved with a native mod's block, opened by a game that leaves the mod out because its
//! library isn't installed (#27742): the client asks before it opens the world, a dedicated server
//! refuses, and neither writes anything to it, whether or not the world says which mods it was saved with.
//! Needs the prepared resources; skipped without them. With `HORIZON_TEST_OFFSCREEN=1` the client draws, which
//! needs a display (`xvfb-run -a`) and a graphics adapter, and the test also presses Don't Open.
#![cfg(unix)]
use serde_json::Value;
use std::{
    collections::BTreeMap,
    fs,
    io::{BufRead, BufReader, Write},
    os::unix::net::UnixStream,
    path::{Path, PathBuf},
    process::{Child, Command, ExitStatus, Stdio},
    sync::mpsc,
    thread,
    time::{Duration, Instant},
};

const LONG: Duration = Duration::from_secs(300);
/// A native mod and a content mod without their library, and what needs the native one: a content mod, and a
/// native mod that is switched off.
const LEFT_OUT: [&str; 4] = [
    "native mod left_out_addon refused: needs left_out_lib ^1, which isn't installed",
    "content mod left_out_skin refused: needs left_out_lib ^1, which isn't installed",
    "content mod left_out_content refused: its dependency left_out_addon didn't load",
    "native mod left_out_off refused: its dependency left_out_addon didn't load",
];
/// The mods whose blocks the question names; the switched-off one isn't left out by the game.
const ASKED: [&str; 3] = ["left_out_addon", "left_out_content", "left_out_skin"];
const ARE_BLOCKS: &str = "execute if block 0 100 0 left_out_addon:machine \
     if block 0 101 0 left_out_content:machine if block 0 102 0 left_out_skin:machine";

fn resources() -> Option<PathBuf> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../.local/horizon-client")
        .join(horizon_core::VANILLA_VERSION);
    root.join("items.json").exists().then_some(root)
}

/// Give the package `dir` of the mod `id` the block `<id>:machine`.
fn block(dir: &Path, id: &str) {
    let blocks = dir.join(format!("data/{id}/horizon/block"));
    fs::create_dir_all(&blocks).unwrap();
    fs::write(
        blocks.join("machine.json"),
        r#"{ "template": "minecraft:iron_block" }"#,
    )
    .unwrap();
}

/// Every file and folder under `dir`, with the files' bytes.
fn contents(dir: &Path) -> BTreeMap<PathBuf, Option<Vec<u8>>> {
    let mut found = BTreeMap::new();
    let mut folders = vec![dir.to_owned()];
    while let Some(folder) = folders.pop() {
        for entry in fs::read_dir(folder).unwrap() {
            let path = entry.unwrap().path();
            let name = path.strip_prefix(dir).unwrap().to_owned();
            if path.is_dir() {
                found.insert(name, None);
                folders.push(path);
            } else {
                found.insert(name, Some(fs::read(path).unwrap()));
            }
        }
    }
    found
}

fn assert_unchanged(before: &BTreeMap<PathBuf, Option<Vec<u8>>>, world: &Path, log: &[String]) {
    let after = contents(world);
    let changed: Vec<_> = before
        .keys()
        .chain(after.keys())
        .filter(|name| before.get(*name) != after.get(*name))
        .collect();
    assert!(
        changed.is_empty(),
        "the world changed: {changed:?}\n{}",
        log.join("\n")
    );
}

fn write_world(files: &BTreeMap<PathBuf, Option<Vec<u8>>>, dir: &Path) {
    fs::create_dir_all(dir).unwrap();
    // A folder comes before what is in it.
    for (name, bytes) in files {
        match bytes {
            None => fs::create_dir(dir.join(name)).unwrap(),
            Some(bytes) => fs::write(dir.join(name), bytes).unwrap(),
        }
    }
}

/// Takes the records of its mods out of the world, as one saved before they existed has none.
fn forget_mods(world: &Path) {
    use horizon_client::save;
    let mut level = save::read_current_level_dat(world).unwrap();
    let horizon_core::nbt::Tag::Compound(root) = &mut level else {
        panic!("{level:?}")
    };
    root.remove(&"fml".into());
    assert!(root.remove(&"horizon".into()).is_some());
    save::write_dat(&save::level_dat_path(world), level).unwrap();
}

/// Whether the client draws, so that its buttons can be pressed.
fn offscreen() -> bool {
    std::env::var_os("HORIZON_TEST_OFFSCREEN").is_some_and(|on| on == "1")
}

/// The game with its mod packages beside it, and the folders of its runs.
struct Install {
    root: tempfile::TempDir,
    resources: PathBuf,
}

impl Install {
    fn new(resources: PathBuf) -> Self {
        let install = Self {
            root: tempfile::tempdir().unwrap(),
            resources,
        };
        let game = Path::new(env!("CARGO_BIN_EXE_horizon-mod-dimension-game"));
        fs::create_dir(install.path("bin")).unwrap();
        if fs::hard_link(game, install.path("bin/game")).is_err() {
            fs::copy(game, install.path("bin/game")).unwrap();
        }
        install.package("left_out_lib", "[native]");
        let addon = install.package(
            "left_out_addon",
            "[dependencies]\nleft_out_lib = '^1'\n[native]",
        );
        block(&addon, "left_out_addon");
        install.package(
            "left_out_off",
            "[dependencies]\nleft_out_addon = '^1'\n[native]",
        );
        for folder in ["server", "client"] {
            for (id, needs) in [
                ("left_out_content", "left_out_addon"),
                ("left_out_skin", "left_out_lib"),
            ] {
                let content = install.path(folder).join("horizon-mods").join(id);
                fs::create_dir_all(&content).unwrap();
                fs::write(
                    content.join("horizon-mod.toml"),
                    format!(
                        "id = '{id}'\nname = '{id}'\nversion = '1.0.0'\napi = '0.2'\n\
                         capabilities = ['registries']\n[dependencies]\n{needs} = '^1'\n"
                    ),
                )
                .unwrap();
                block(&content, id);
            }
            fs::write(
                install.path(folder).join("horizon-mods.txt"),
                "mod.left_out_content:true\nmod.left_out_skin:true\nmod.left_out_off:false\n",
            )
            .unwrap();
        }
        install
    }

    fn path(&self, name: &str) -> PathBuf {
        self.root.path().join(name)
    }

    fn package(&self, id: &str, manifest: &str) -> PathBuf {
        let dir = self.path("bin/horizon-native-mods").join(id);
        fs::create_dir_all(dir.join("src")).unwrap();
        fs::write(
            dir.join("horizon-mod.toml"),
            format!(
                "id = '{id}'\nname = '{id}'\nversion = '1.0.0'\napi = '0.2'\nside = 'both'\ncapabilities = ['registries']\n{manifest}\n\
                 game = '{}'\nhorizon = '{}'\nmixins = '{}'\n",
                horizon_core::VANILLA_VERSION,
                "a".repeat(40),
                "b".repeat(40)
            ),
        )
        .unwrap();
        fs::write(
            dir.join("Cargo.toml"),
            format!("[package]\nname = '{id}'\nversion = '1.0.0'\n"),
        )
        .unwrap();
        fs::write(dir.join("src/lib.rs"), "// Built into the executable.\n").unwrap();
        dir
    }

    /// Take the library out of the installation, or put it back.
    fn set_library(&self, installed: bool) {
        let (here, away) = (
            self.path("bin/horizon-native-mods/left_out_lib"),
            self.path("left_out_lib"),
        );
        let (from, to) = if installed {
            (away, here)
        } else {
            (here, away)
        };
        fs::rename(from, to).unwrap();
    }

    fn start(&self, folder: &str, args: &[&str]) -> Game {
        let library = self.path("bin/horizon-native-mods/left_out_lib").exists();
        let mut command = Command::new(self.path("bin/game"));
        command
            .arg("--resources")
            .arg(&self.resources)
            .args(args)
            .current_dir(self.path(folder))
            .env(
                "HORIZON_TEST_LIBRARY_MODS",
                if library { "with" } else { "without" },
            )
            .env("HORIZON_NO_AUDIO", "1")
            .env("HORIZON_LAUNCHER_NO_SELF_UPDATE", "1")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        for (key, folder) in [
            ("HORIZON_HOME", "home"),
            ("HORIZON_LAUNCHER_HOME", "launcher"),
            ("XDG_DATA_HOME", "data"),
            ("XDG_CONFIG_HOME", "config"),
        ] {
            command.env(key, self.path(folder));
        }
        let mut child = command.spawn().unwrap();
        let (sender, lines) = mpsc::channel();
        for stream in [
            Box::new(child.stdout.take().unwrap()) as Box<dyn std::io::Read + Send>,
            Box::new(child.stderr.take().unwrap()),
        ] {
            let sender = sender.clone();
            thread::spawn(move || {
                for line in BufReader::new(stream).lines().map_while(Result::ok) {
                    let _ = sender.send(line);
                }
            });
        }
        Game {
            child,
            lines,
            log: Vec::new(),
        }
    }

    fn server(&self) -> Game {
        self.start("server", &["--dedicated", "--nogui"])
    }

    /// A client without a window, and its control connection.
    fn client(&self, args: &[&str]) -> (Game, Control) {
        let socket = self.path("ctl.sock");
        let _ = fs::remove_file(&socket);
        let display = if offscreen() {
            "--offscreen"
        } else {
            "--headless"
        };
        let mut all = vec![display, "--control-socket", socket.to_str().unwrap()];
        all.extend(args);
        let mut game = self.start("client", &all);
        let started = Instant::now();
        let stream = loop {
            if let Ok(stream) = UnixStream::connect(&socket) {
                break stream;
            }
            assert!(
                game.child.try_wait().unwrap().is_none() && started.elapsed() < LONG,
                "the client never answered:\n{}",
                game.read_log()
            );
            thread::sleep(Duration::from_millis(100));
        };
        stream.set_read_timeout(Some(LONG)).unwrap();
        (game, Control(BufReader::new(stream)))
    }
}

/// A running game, reaped on assertion failures too.
struct Game {
    child: Child,
    lines: mpsc::Receiver<String>,
    log: Vec<String>,
}

impl Drop for Game {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Game {
    fn read_log(&mut self) -> String {
        self.log.extend(self.lines.try_iter());
        self.log.join("\n")
    }

    /// Reads the log until a new line holds `text`.
    fn wait_for(&mut self, text: &str) {
        let started = Instant::now();
        loop {
            let line = self
                .lines
                .recv_timeout(LONG.saturating_sub(started.elapsed()))
                .unwrap_or_else(|_| panic!("no {text:?}:\n{}", self.log.join("\n")));
            let found = line.contains(text);
            self.log.push(line);
            if found {
                return;
            }
        }
    }

    fn console(&mut self, line: &str) {
        writeln!(self.child.stdin.as_mut().unwrap(), "{line}").unwrap();
    }

    /// Waits until the game has ended by itself, with its whole log read. A server that opens its
    /// world meanwhile won't end.
    fn ended(&mut self) -> ExitStatus {
        let started = Instant::now();
        while let Ok(line) = self
            .lines
            .recv_timeout(LONG.saturating_sub(started.elapsed()))
        {
            let opened = line.contains("Done (");
            self.log.push(line);
            assert!(!opened, "the world opened:\n{}", self.log.join("\n"));
        }
        assert!(
            started.elapsed() < LONG,
            "the game never ended:\n{}",
            self.log.join("\n")
        );
        self.child.wait().unwrap()
    }
}

struct Control(BufReader<UnixStream>);

impl Control {
    fn send(&mut self, line: &str) -> Value {
        writeln!(self.0.get_mut(), "{line}").unwrap();
        let mut reply = String::new();
        self.0.read_line(&mut reply).unwrap();
        serde_json::from_str(&reply).unwrap_or_else(|_| panic!("{line}: {reply:?}"))
    }

    /// Waits for a title menu whose mode `fits`, and returns that menu.
    fn wait_for_menu(&mut self, game: &mut Game, fits: impl Fn(&str) -> bool) -> Value {
        let started = Instant::now();
        loop {
            let state = self.send("state");
            if let Some(mode) = state["menu"]["mode"].as_str()
                && fits(mode)
            {
                return state["menu"].clone();
            }
            assert!(
                started.elapsed() < LONG && state["player"].is_null(),
                "{state}\n{}",
                game.read_log()
            );
            thread::sleep(Duration::from_millis(50));
        }
    }
}

#[test]
#[ignore = "daily"]
fn a_world_of_a_mod_left_out_without_its_library_stays_closed_and_unchanged() {
    let Some(resources) = resources() else {
        return;
    };
    let install = Install::new(resources);
    let port = std::net::TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    fs::write(
        install.path("server/server.properties"),
        format!(
            "server-ip=127.0.0.1\nserver-port={port}\nonline-mode=false\nlevel-name=world\nlevel-seed=12345\n\
             view-distance=3\nsimulation-distance=3\npause-when-empty-seconds=-1\n"
        ),
    )
    .unwrap();
    fs::write(install.path("server/eula.txt"), "eula=true\n").unwrap();
    let world = install.path("server/world");

    // The world is saved with a block of each mod that will be left out.
    let mut server = install.server();
    server.wait_for("Done (");
    server.console("forceload add 0 0");
    server.wait_for("force load");
    for (y, id) in (100..).zip(ASKED) {
        server.console(&format!("setblock 0 {y} 0 {id}:machine"));
        server.wait_for("Changed the block");
    }
    server.console(ARE_BLOCKS);
    server.wait_for("Test passed");
    server.console("stop");
    assert!(server.ended().success(), "{}", server.log.join("\n"));
    let as_saved = contents(&world);

    // The library is gone. A world that keeps records of its mods, then one from before there were any.
    install.set_library(false);
    let save = install.path("client/saves/World");
    fs::write(
        install.path("client/options.txt"),
        "onboardAccessibility:false\n",
    )
    .unwrap();
    for recorded in [true, false] {
        if !recorded {
            forget_mods(&world);
        }
        let saved = contents(&world);
        assert_eq!(saved == as_saved, recorded);

        // The server names what is missing and doesn't open the world.
        let mut server = install.server();
        assert!(!server.ended().success(), "{}", server.log.join("\n"));
        let log = server.log.join("\n");
        let unsaid = "it doesn't say which mods it was saved with";
        assert_eq!(log.contains(unsaid), !recorded, "{log}");
        for text in LEFT_OUT
            .iter()
            .chain(&["Mods are missing", "--allowMissingMods"])
        {
            assert!(log.contains(text), "no {text:?}:\n{log}");
        }
        assert_unchanged(&saved, &world, &server.log);

        // The client asks, for a world opened from the title and for one named at launch.
        let _ = fs::remove_dir_all(&save);
        write_world(&saved, &save);
        for args in [&[][..], &["--world", "World"]] {
            let (mut client, mut control) = install.client(args);
            if args.is_empty() {
                control.wait_for_menu(&mut client, |_| true);
                let opened = control.send("open World");
                assert!(opened["error"].is_null(), "{opened}");
            }
            let question = control.wait_for_menu(&mut client, |mode| mode == "missing-mods");
            let missing: Vec<_> = (question["missing"].as_array().unwrap().iter())
                .map(|m| (m["mod"].as_str().unwrap(), m["blocks"] == true))
                .collect();
            assert_eq!(missing, ASKED.map(|id| (id, recorded)), "{question}");
            let answered = offscreen();
            if answered {
                let pressed = control.send("click-button Don't Open");
                assert!(pressed["error"].is_null(), "{pressed}");
            }
            // The question stays until it is answered, and the world is closed either way.
            thread::sleep(Duration::from_secs(2));
            let state = control.send("state");
            let mode = state["menu"]["mode"].as_str().expect("a title menu");
            assert_eq!(mode != "missing-mods", answered, "{state}");
            assert!(state["player"].is_null(), "{state}");
            control.send("quit");
            client.ended();
            let log = client.log.join("\n");
            for text in LEFT_OUT {
                assert!(log.contains(text), "no {text:?}:\n{log}");
            }
            assert_unchanged(&saved, &save, &client.log);
        }
    }

    // With the library back, the world opens with its blocks.
    install.set_library(true);
    let mut server = install.server();
    server.wait_for("Done (");
    server.console(ARE_BLOCKS);
    server.wait_for("Test passed");
}
