"""
MetaClaw WeChat Bot — message listener + responder
Communicates with Node.js through bounded METACLAW-YAML/1 byte frames.

Protocol:
  Each frame is an ASCII header with UTF-8 byte count followed by one YAML
  mapping. Events have type ready (contact), message (sender, text), or error
  (message). Stdout is data only; diagnostics belong on stderr.

  Commands have type send (to, text) or stop. Invalid frames stop the worker.

Usage:
  python python/simulation/wechat_bot.py [--contact "Alice"] [--poll-interval 2.0]

Setup:
  1. Run: MetaClaw\\setup_wechat.bat  (installs wxauto)
  2. Make sure WeChat desktop is running and logged in on Windows.
  3. Set METACLAW_WECHAT=1 in .env
  4. Optionally set METACLAW_WECHAT_CONTACT=Alice to specify who to listen to.
     Leave blank to listen to the first recent chat session.
"""

from __future__ import annotations

import argparse
from metaclaw_core.yaml_frame import encode_frame, read_frame
import sys
import threading
import time

_EMIT_LOCK = threading.Lock()

def _emit(obj: dict) -> None:
    """Serialize concurrent producer events without interleaving frame bytes."""
    frame = encode_frame(obj)
    with _EMIT_LOCK:
        sys.stdout.buffer.write(frame)
        sys.stdout.buffer.flush()

def _read_commands(wx, contact: str, stop_event: threading.Event) -> None:
    """Read instructions from stdin (sent by Node.js) in a background thread."""
    while not stop_event.is_set():
        try:
            present, cmd = read_frame(sys.stdin.buffer)
            if not present:
                stop_event.set()
                break
            if not isinstance(cmd, dict) or cmd.get('type') not in {'send', 'stop'}:
                raise ValueError('Invalid command type')
            if cmd['type'] == 'send' and (not isinstance(cmd.get('to'), str) or not isinstance(cmd.get('text'), str)):
                raise ValueError('Send requires text and to strings')
        except (ValueError, OSError) as exc:
            _emit({"type": "error", "message": f"Invalid owned YAML IPC: {exc}"})
            stop_event.set()
            break

        if cmd.get("type") == "stop":
            stop_event.set()
            break
        elif cmd.get("type") == "send":
            target = cmd.get("to") or contact
            text = cmd.get("text", "")
            try:
                wx.SendMsg(text, who=target)
            except Exception as e:
                _emit({"type": "error", "message": f"WeChat send failed: {e}"})


def main() -> None:
    parser = argparse.ArgumentParser(description="MetaClaw WeChat Bot")
    parser.add_argument("--contact", default="", help="WeChat contact to listen to (blank = first session)")
    parser.add_argument("--poll-interval", type=float, default=2.0, help="Polling interval in seconds")
    args = parser.parse_args()

    try:
        from wxauto import WeChat  # type: ignore
    except ImportError:
        _emit({"type": "error", "message": "wxauto not installed. Run setup_wechat.bat for the metaclawsim environment first."})
        sys.exit(1)

    try:
        wx = WeChat()
    except Exception as e:
        _emit({"type": "error", "message": f"WeChat init failed: {e}. Is WeChat desktop running?"})
        sys.exit(1)

    # Determine which contact to listen to
    contact = args.contact.strip()
    if not contact:
        try:
            sessions = wx.GetSessionList()
            contact = sessions[0] if sessions else ""
        except Exception:
            pass

    if not contact:
        _emit({"type": "error", "message": "No WeChat contact found. Set --contact or make sure WeChat has recent chats."})
        sys.exit(1)

    # Register listener on the target contact
    try:
        wx.AddListenChat(who=contact, savepic=False)
    except Exception as e:
        _emit({"type": "error", "message": f"Could not add listen chat for '{contact}': {e}"})
        sys.exit(1)

    _emit({"type": "ready", "contact": contact})

    stop_event = threading.Event()

    # Background thread for receiving Node.js commands (send / stop)
    cmd_thread = threading.Thread(target=_read_commands, args=(wx, contact, stop_event), daemon=True)
    cmd_thread.start()

    # Main polling loop — read new messages from WeChat
    while not stop_event.is_set():
        try:
            msgs = wx.GetListenMessage()
            for who, messages in (msgs or {}).items():
                for msg in (messages or []):
                    # wxauto message objects have .type and .content attributes
                    try:
                        msg_type = getattr(msg, "type", "")
                        content = getattr(msg, "content", "")
                        # Only forward text messages from monitored contact
                        if msg_type in ("friend", "") and content:
                            _emit({"type": "message", "sender": who, "text": str(content)})
                    except Exception as e:
                        _emit({"type": "error", "message": f"Message parse error: {e}"})
        except Exception as e:
            _emit({"type": "error", "message": f"Poll error: {e}"})

        time.sleep(args.poll_interval)


if __name__ == "__main__":
    main()
