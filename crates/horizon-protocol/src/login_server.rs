//! The server's half of the 26.4 login (docs: `ServerLoginPacketListenerImpl` and
//! `SessionKeyExchange`): the key packet, the client's key and signature, then
//! the connection options. The LAN host and the proxy both run this one code.
use crate::{
    Result,
    connection::Connection,
    crypto::{
        KeyExchange, OPTION_ENCRYPTION, Peer, SessionInfo, SessionKeys, Side, public_key_from_der,
    },
    packets::login,
};

/// `ServerLoginPacketListenerImpl`: send `ClientboundKeyPacket`, read the
/// client's `ServerboundKeyPacket`, agree on the shared secret and verify the
/// client's signature. `hasJoinedServer` runs between this and
/// [`apply_encryption`], so a refused login goes out unencrypted.
pub fn key_exchange(
    c: &mut Connection,
    exchange: &KeyExchange,
    server_der: &[u8],
    name: &str,
) -> Result<SessionKeys> {
    let mut salt_bytes = [0u8; 8];
    crate::crypto::random_bytes(&mut salt_bytes)?;
    let salt = i64::from_be_bytes(salt_bytes);
    c.send(
        &login::Clientbound::Key(login::Key {
            salt,
            server_id: "server".into(),
            public_key: server_der.to_vec(),
            should_authenticate: true,
        })
        .encode(),
    )?;
    let (id, payload) = c.recv()?;
    let (client_key_der, signature) = match login::Serverbound::decode(id, &payload)? {
        login::Serverbound::Key(k) => (k.client_key, k.signature),
        _ => return Err(crate::Error::new("unexpected packet during login")),
    };
    let client_key = public_key_from_der(&client_key_der)?;
    let shared = exchange.agree(&client_key)?;
    let keys = SessionKeys::derive(
        &shared,
        SessionInfo {
            protocol: c.session_protocol(),
            salt,
            authentication_requested: true,
        },
        Peer {
            name: "server",
            key_der: server_der,
        },
        Peer {
            name,
            key_der: &client_key_der,
        },
    );
    if !keys.verify_integrity_digest(&signature) {
        return Err(crate::Error::new("signature mismatch"));
    }
    Ok(keys)
}

/// `ServerLoginPacketListenerImpl`: send `ApplyOptions(ENCRYPTION)`, read the
/// client's `OptionsApplied`, then switch encryption on.
pub fn apply_encryption(c: &mut Connection, keys: &SessionKeys) -> Result<()> {
    c.send(
        &login::Clientbound::ApplyOptions(login::ApplyOptions {
            options: OPTION_ENCRYPTION,
        })
        .encode(),
    )?;
    let (id, payload) = c.recv()?;
    match login::Serverbound::decode(id, &payload)? {
        login::Serverbound::OptionsApplied(_) => {}
        _ => return Err(crate::Error::new("unexpected packet during login")),
    }
    let (inbound, outbound) = keys.stream_keys(Side::A);
    let (server_to_client, client_to_server) = keys.iv_pair();
    c.enable_encryption_keys(
        (&inbound, &client_to_server),
        (&outbound, &server_to_client),
    );
    Ok(())
}

/// The login an older client (accept-older-clients) knows, ServerLoginPacketListenerImpl.handleKey before
/// 26.4: an RSA public key and a challenge, the client's encrypted secret back, and the connection encrypted
/// with that secret at once. The session service's server hash.
pub fn legacy_key_exchange(
    c: &mut Connection,
    key_pair: Option<&(crate::rsa::RsaPrivateKey, Vec<u8>)>,
    version: crate::adapter::ServerVersion,
) -> std::result::Result<String, String> {
    use crate::{adapter::ServerVersion, buf::Writer, crypto::server_hash};
    let e = |e: crate::Error| e.to_string();
    let protocol_error = || "Protocol error".to_owned();
    let (key, public_der) = key_pair.ok_or_else(protocol_error)?;
    let mut challenge = [0u8; 4];
    crate::crypto::random_bytes(&mut challenge).map_err(e)?;
    // ClientboundHelloPacket; 1.20.5 added whether the client authenticates.
    let mut w = Writer::new();
    w.varint(crate::ids::login::clientbound::KEY);
    w.string("");
    w.byte_array(public_der);
    w.byte_array(&challenge);
    if !version.at_most(ServerVersion::V1_20_3) {
        w.bool(true);
    }
    c.send(&w.data).map_err(e)?;
    let (id, payload) = c.recv().map_err(e)?;
    if id != crate::ids::login::serverbound::KEY {
        return Err("Unexpected packet during login".into());
    }
    // ServerboundKeyPacket: the encrypted secret, then the encrypted challenge.
    let mut r = crate::buf::Reader::new(&payload);
    let (secret, answer) = (r.byte_array(256).map_err(e)?, r.byte_array(256).map_err(e)?);
    // ServerboundKeyPacket.isChallengeValid and getSecretKey.
    if key.decrypt(&answer).ok().as_deref() != Some(&challenge[..]) {
        return Err(protocol_error());
    }
    let secret: [u8; 16] = key
        .decrypt(&secret)
        .ok()
        .and_then(|s| s.try_into().ok())
        .ok_or_else(protocol_error)?;
    let digest = server_hash("", &secret, public_der);
    c.enable_encryption(&secret);
    Ok(digest)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{adapter::ServerVersion, connection::Pipe};

    /// A 26.4 client signs with its own protocol number, 778.
    #[test]
    fn a_26_4_client_passes_the_key_exchange() {
        let (server, client) = Pipe::pair();
        let client = std::thread::spawn(move || {
            let mut c = Connection::local(client);
            let (id, payload) = c.recv().unwrap();
            let login::Clientbound::Key(hello) = login::Clientbound::decode(id, &payload).unwrap()
            else {
                panic!("expected the server's key");
            };
            let exchange = KeyExchange::from_secret([2; 32]);
            let der = exchange.public_key_der();
            let server_key = public_key_from_der(&hello.public_key).unwrap();
            let keys = SessionKeys::derive(
                &exchange.agree(&server_key).unwrap(),
                SessionInfo {
                    protocol: 778,
                    salt: hello.salt,
                    authentication_requested: true,
                },
                Peer {
                    name: "server",
                    key_der: &hello.public_key,
                },
                Peer {
                    name: "Alex",
                    key_der: &der,
                },
            );
            let reply = login::ClientKey {
                client_key: der.to_vec(),
                signature: keys.integrity_digest(),
            };
            c.send(&login::Serverbound::Key(reply).encode()).unwrap();
        });
        let mut c = Connection::local(server);
        c.serve_older(ServerVersion::V26_4);
        let exchange = KeyExchange::from_secret([1; 32]);
        let keys = key_exchange(&mut c, &exchange, &exchange.public_key_der(), "Alex");
        client.join().unwrap();
        keys.unwrap();
    }
}
