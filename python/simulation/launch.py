#!/usr/bin/env python
"""
MetaClaw simulation server launcher.
Starts the Flask simulation server. Used by MetaClaw engine.

Usage: python launch.py [--port 8505]
"""
import sys
import os

# Match the production entrypoint, including direct development launches.
sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import argparse

# Add modules to path
sys.path.insert(0, os.path.dirname(__file__))

def main():
    parser = argparse.ArgumentParser()
    default_port = int(os.environ.get("METACLAW_FLASK_PORT", "8505"))
    parser.add_argument('--port', type=int, default=default_port)
    args = parser.parse_args()

    # Import app from local simulation dir
    from app import app
    app.run(host='127.0.0.1', port=args.port, debug=False)

if __name__ == '__main__':
    main()
