"""
MetaClaw WeChat Notifier
Sends a notification message to the first contact in the WeChat Windows desktop app.

Requirements:
    pip install wxauto

Usage:
    python wechat_notify.py "Your simulation is complete."
    python wechat_notify.py "Simulation complete." --contact "Alice"

The script connects to the running WeChat desktop app (must be logged in on Windows)
and sends a message to the first recent contact, or to --contact if specified.
"""
from __future__ import annotations

import argparse
import sys
def send_wechat_message(message: str, contact: str | None = None) -> None:
    try:
        from wxauto import WeChat  # type: ignore[import]
    except ImportError:
        print(
            "ERROR: wxauto is not installed.\n"
            "Run:  conda activate metaclawsim && pip install wxauto\n"
            "Or:   setup_wechat.bat",
            file=sys.stderr,
        )
        sys.exit(1)

    try:
        wx = WeChat()
    except Exception as exc:
        print(
            f"ERROR: Could not connect to WeChat desktop app.\n"
            f"Make sure WeChat is running and you are logged in on Windows.\n"
            f"Details: {exc}",
            file=sys.stderr,
        )
        sys.exit(1)

    # Determine target contact
    target = contact
    if not target:
        try:
            sessions = wx.GetSessionList()
            if not sessions:
                print(
                    "ERROR: WeChat session list is empty.\n"
                    "Make sure you have at least one recent chat in WeChat.",
                    file=sys.stderr,
                )
                sys.exit(1)
            target = sessions[0]
        except Exception as exc:
            print(
                f"ERROR: Could not get WeChat session list.\n"
                f"Details: {exc}",
                file=sys.stderr,
            )
            sys.exit(1)

    # Send the message
    try:
        wx.SendMsg(message, who=target)
        print(f"[wechat] Message sent to: {target}")
    except Exception as exc:
        print(
            f"ERROR: Failed to send WeChat message to '{target}'.\n"
            f"Details: {exc}",
            file=sys.stderr,
        )
        sys.exit(1)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Send a notification to the first WeChat contact on Windows.",
    )
    parser.add_argument("message", help="The message text to send.")
    parser.add_argument(
        "--contact",
        default=None,
        help="WeChat contact name to send to (default: first recent contact).",
    )
    args = parser.parse_args()

    if not args.message.strip():
        print("ERROR: Message cannot be empty.", file=sys.stderr)
        sys.exit(1)

    send_wechat_message(args.message.strip(), args.contact)


if __name__ == "__main__":
    main()
