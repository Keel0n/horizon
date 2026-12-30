//! What the server's hub tells players by who they are also reaches the players a region's hub holds.
use super::*;
use horizon_core::provenance::{Alert, AlertKind, Flush, Policy, Sink};
use std::sync::mpsc::Receiver;

const HOME: u128 = 1;
const OPERATOR: u128 = 2;
const PLAYER: u128 = 3;

/// A server's hub with the operator [`HOME`], and a region's hub with [`OPERATOR`] and [`PLAYER`].
fn server_and_region() -> (Hub, Hub, [Receiver<crate::lan::Out>; 3]) {
    let (mut server, home) = hub_with_a_guest();
    let operator = add_broadcast_test_guest(&mut server, OPERATOR as u32);
    let player = add_broadcast_test_guest(&mut server, PLAYER as u32);
    for (index, uuid) in [HOME, OPERATOR].into_iter().enumerate() {
        server.ops.insert(uuid, 4);
        server.guests.update(index, |g| g.permission = 4);
    }
    server.publish_roster();
    let mut region = server.region_shell();
    let away = server.split_guests(1, |conn| (conn != HOME as u32).then_some(0));
    region.guests.extend(away.into_iter().flatten());
    assert_eq!((server.guests.len(), region.guests.len()), (1, 2));
    let sent = [home, operator, player];
    sent.iter().for_each(|rx| drop(packets(rx)));
    (server, region, sent)
}

fn packets(rx: &Receiver<crate::lan::Out>) -> Vec<C> {
    let mut out = Vec::new();
    // A broadcast may go out through the connection's writer: wait for the last of it.
    while let Ok(sent) = rx.recv_timeout(std::time::Duration::from_millis(300)) {
        let bodies = match sent {
            crate::lan::Out::Packet(body) => vec![body],
            crate::lan::Out::Packets(many) => many,
            crate::lan::Out::Disconnect(_) => Vec::new(),
        };
        for body in bodies {
            let mut reader = horizon_protocol::buf::Reader::new(&body);
            let id = reader.varint().unwrap();
            out.push(C::decode(id, reader.rest()).unwrap());
        }
    }
    out
}

/// `PlayerList.tick`'s `UPDATE_LATENCY` lists every player of the server, and every player gets it.
#[test]
fn the_pings_of_a_regions_players_are_sent_to_everyone() {
    let (mut server, mut region, sent) = server_and_region();
    for (g, ping) in region.guests.iter().zip([20, 30]) {
        g.latency.store(ping, std::sync::atomic::Ordering::Relaxed);
    }
    server.guests[0]
        .latency
        .store(10, std::sync::atomic::Ordering::Relaxed);
    // Everyone has everyone in their list by now.
    server.sync_tab_lists();
    region.sync_tab_lists();
    sent.iter().for_each(|rx| drop(packets(rx)));
    server.ticks = 601;
    server.end_tick();
    for rx in &sent {
        let pings: Vec<_> = packets(rx)
            .into_iter()
            .filter_map(|p| match p {
                C::PlayerInfoUpdate(u) if u.actions == 16 => Some(u.entries),
                _ => None,
            })
            .flatten()
            .map(|e| (e.uuid, e.latency))
            .collect();
        assert_eq!(
            pings,
            [(HOME, Some(10)), (OPERATOR, Some(20)), (PLAYER, Some(30))]
        );
    }
}

/// `DedicatedServer.sendLowDiskSpaceWarning` goes to the administrators, wherever they are.
#[test]
fn the_low_disk_space_warning_reaches_the_operators_in_a_region() {
    let (server, _region, sent) = server_and_region();
    server.send_low_disk_space_warning();
    let warned = sent.each_ref().map(|rx| {
        packets(rx)
            .iter()
            .filter(|p| matches!(p, C::LowDiskSpaceWarning(_)))
            .count()
    });
    assert_eq!(warned, [1, 1, 0]);
}

/// One notice for the operators.
#[derive(Default)]
struct Notice(std::sync::Mutex<Vec<Alert>>);

impl Sink for Notice {
    fn policy(&self) -> Policy {
        Policy::default()
    }
    fn reserve(&self, count: u32) -> std::ops::Range<u64> {
        1..1 + u64::from(count)
    }
    fn transaction(
        &self,
        _: &horizon_core::provenance::Transaction<'_>,
    ) -> horizon_core::provenance::Verdict {
        horizon_core::provenance::Verdict::Allow
    }
    fn census(&self, _: &horizon_core::provenance::Census<'_>) {}
    fn alerts(&self, out: &mut Vec<Alert>) {
        out.append(&mut self.0.lock().unwrap());
    }
    fn flush(&self, _: Flush) {}
}

/// A notice to the operators reaches each of them once, in a region or not, and nobody else.
#[test]
fn a_notice_to_the_operators_reaches_those_in_a_region() {
    let (mut server, _region, sent) = server_and_region();
    let notice = Notice::default();
    notice.0.lock().unwrap().push(Alert {
        kind: AlertKind::StorageDegraded,
        tick: 1,
        id: horizon_core::provenance::StackId::from_raw(1),
        item: "".into(),
        actor: None,
        detail: String::new(),
        post_crash: false,
    });
    server.set_provenance(Some(Arc::new(notice)));
    server.drain_provenance_alerts();
    let told = sent.each_ref().map(|rx| {
        packets(rx)
            .iter()
            .filter(|p| matches!(p, C::SystemChat(_)))
            .count()
    });
    assert_eq!(told, [1, 1, 0]);
}
