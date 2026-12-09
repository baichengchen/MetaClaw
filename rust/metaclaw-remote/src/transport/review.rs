//! Explicit host-key review without password authentication or remote commands.
use super::*;
use crate::preset::store::ObservedHostKey;
impl Connection {
    pub fn observe_host_key(preset: &Preset, timeout: Duration) -> Result<ObservedHostKey, Error> {
        if timeout.is_zero() || timeout > Duration::from_secs(15) {
            return Err(Error::InvalidRequest);
        }
        let deadline = Instant::now() + timeout;
        let addresses = resolve(&preset.host, preset.port, deadline)?;
        let mut socket = None;
        for address in addresses.into_iter().take(8) {
            if let Ok(s) = TcpStream::connect_timeout(&address, remaining(deadline)?) {
                socket = Some(s);
                break;
            }
        }
        let socket = socket.ok_or(Error::ConnectFailed)?;
        let mut session = Session::new().map_err(|_| Error::ConnectFailed)?;
        session.set_tcp_stream(socket);
        session.set_timeout(phase_timeout_ms(Some(deadline))?);
        session.handshake().map_err(|_| Error::ConnectFailed)?;
        let key = session.host_key().ok_or(Error::HostKeyMissing)?.0;
        let n = u32::from_be_bytes(
            key.get(..4)
                .ok_or(Error::HostKeyMissing)?
                .try_into()
                .map_err(|_| Error::HostKeyMissing)?,
        ) as usize;
        let kind = std::str::from_utf8(key.get(4..4 + n).ok_or(Error::HostKeyMissing)?)
            .map_err(|_| Error::HostKeyMissing)?
            .to_owned();
        host_algorithms(&kind)?;
        let observed = ObservedHostKey {
            kind,
            encoded: STANDARD.encode(key),
        };
        session.set_timeout(phase_timeout_ms(Some(deadline))?);
        session
            .disconnect(None, "host-key review only; no authentication", None)
            .map_err(|_| Error::CleanupUnconfirmed)?;
        Ok(observed)
    }
}
