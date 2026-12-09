from unittest.mock import Mock

import pytest

from metaclaw_core.loopback_forward import ReconnectingChannels


def client(active=True):
    value = Mock()
    value.get_transport.return_value.is_active.return_value = active
    return value


def test_expired_connection_is_replaced_for_next_request():
    first, second = client(), client()
    connect = Mock(side_effect=[first, second])
    channels = ReconnectingChannels(connect, 8796)
    channels.open(("127.0.0.1", 1234))
    first.get_transport.return_value.is_active.return_value = False
    result = channels.open(("127.0.0.1", 1235))
    assert result == second.get_transport.return_value.open_channel.return_value
    first.close.assert_called_once()
    second.get_transport.return_value.set_keepalive.assert_called_once_with(30)
    second.get_transport.return_value.open_channel.assert_called_once_with(
        "direct-tcpip", ("127.0.0.1", 8796), ("127.0.0.1", 1235), timeout=15,
    )


def test_live_transport_refusal_is_not_retried():
    ssh = client()
    ssh.get_transport.return_value.open_channel.side_effect = OSError("service unavailable")
    connect = Mock(return_value=ssh)
    channels = ReconnectingChannels(connect, 8796)
    with pytest.raises(OSError):
        channels.open(("127.0.0.1", 1234))
    connect.assert_called_once()
    ssh.get_transport.return_value.open_channel.assert_called_once()


def test_expiration_during_channel_open_reconnects_once_without_payload_replay():
    first, second = client(), client()
    first.get_transport.return_value.is_active.side_effect = [True, False]
    first.get_transport.return_value.open_channel.side_effect = OSError("expired")
    channels = ReconnectingChannels(Mock(side_effect=[first, second]), 8796)
    result = channels.open(("127.0.0.1", 1234))
    assert result == second.get_transport.return_value.open_channel.return_value
    result.sendall.assert_not_called()


@pytest.mark.parametrize("port", [True, 0, 65536, "8796"])
def test_invalid_ports(port):
    with pytest.raises(ValueError):
        ReconnectingChannels(Mock(), port)
