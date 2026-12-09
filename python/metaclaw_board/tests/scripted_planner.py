"""TEST-ONLY deterministic stand-in for a model driving the assistant tools.

``ScriptedPlannerForTests`` lets the tool surface be exercised end to end for the
owner's two demo sentences without a model. It lives under ``tests/`` and is
imported by nothing in the service, the worker or ``assistant_tools``; no service
operation can reach it. It is not a planner for users: it recognises only an
impedance target ("... 50 ohm ...") and an M<size> screw-hole request, and makes
the same tool calls a model is asked to make (describe, plan, check, explain).
"""
from __future__ import annotations

import re

OHM = re.compile(r"(\d+(?:\.\d+)?)\s*(?:ohm|ohms|Ω)\b", re.IGNORECASE)
SCREW = re.compile(r"\bm(\d+(?:\.\d+)?)\b", re.IGNORECASE)


class ScriptedPlannerForTests:
    """``call(tool, arguments) -> assistant-call result``; ``run(sentence)`` returns the transcript."""

    def __init__(self, call, max_steps=8):
        self.call, self.max_steps = call, max_steps

    def run(self, sentence):
        steps, candidates = [], []

        def step(tool, arguments):
            if len(steps) >= self.max_steps:
                raise RuntimeError("scripted planner exceeded its step bound")
            result = self.call(tool, arguments)
            steps.append({"tool": tool, "arguments": arguments, "status": result["status"],
                          "summary": result["summary"], "candidate": result.get("candidate")})
            if result.get("candidate") and result["candidate"]["id"] not in candidates:
                candidates.append(result["candidate"]["id"])
            return result

        ohm, screw = OHM.search(sentence), SCREW.search(sentence)
        if ohm:
            target = float(ohm.group(1))
            step("describe_selection", {})
            step("net_line_details", {"target_ohm": target})
            plan = step("plan_impedance_target", {"target_ohm": target})
        elif screw and "hole" in sentence.lower():
            plan = step("plan_mounting_holes_per_edge", {"hole": "M" + screw.group(1)})
        else:
            return {"steps": steps, "candidates": candidates,
                    "reply": "No tool covers this request: the tools change track widths toward an impedance "
                             "target and place M3 mounting holes per outline edge."}
        if plan["status"] != "ok":
            return {"steps": steps, "candidates": candidates, "reply": plan["summary"]}
        identity = plan["candidate"]["id"]
        check = step("check_candidate", {"candidate": identity})
        explain = step("explain_limits", {"candidate": identity})
        reply = "\n".join([plan["summary"], check["summary"], explain["summary"],
                           "Nothing is applied until you accept the candidate in the page."])
        return {"steps": steps, "candidates": candidates, "reply": reply}
