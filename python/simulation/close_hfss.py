"""Close HFSS if it's running. Used as a session-end cleanup hook."""
from metaclaw_core import external_json  # Claude Code hook output requires JSON.
import sys

def main():
    try:
        from modeler import HFSSModeler
        m = HFSSModeler()
        state = m.state()
        if state.get("hfss_running"):
            result = m.close_hfss(
                log=lambda msg: None,
                phase=lambda p, d, pr: None,
            )
            print(external_json.dumps({
                "systemMessage": f"HFSS closed automatically. {result.get('message', '')}".strip()
            }))
        else:
            # HFSS not running, nothing to do
            print(external_json.dumps({"suppressOutput": True}))
    except Exception as e:
        # Don't block session end on errors
        print(external_json.dumps({"suppressOutput": True}))

if __name__ == "__main__":
    main()
