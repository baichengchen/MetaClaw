"""Read-only verification of the completed, one-transaction operator supersession.

The original bounded maintenance invocation is historical. Fresh YAML journal
code cannot use its original JSON authorization to mutate a transaction or
launch a process. No host journal, configuration, inventory or mutex is opened
implicitly by this tool.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
TARGET="design-03e815f84b8445d986f55975810a5214"
ACTIVE="pyaedt_config"
AUTH_SCHEMA="metaclaw.hfss-operator-supersession-authorization/1"
ACTION="supersede_abandoned_preserve_current_configuration"


def protocol():
    # Retained, source-only scripts bootstrap; no native package discovery.
    python_root=str(ROOT/"python")
    if python_root not in sys.path:sys.path.insert(0,python_root)
    from metaclaw_hfss.runtime import native_protocol
    return native_protocol


def require(ok,message):
    if not ok:raise ValueError(message)


def read_original(path):
    path=Path(path)
    require(path.is_absolute(),"Retained evidence requires absolute filesystem paths")
    require(path.suffix==".json" and path.is_file() and not path.is_symlink()
            and path.stat().st_size<=256*1024,"Original evidence requires a bounded regular JSON file")
    return protocol().object_bytes(path.read_bytes(),"original operator evidence",max_bytes=256*1024)


def verify_retained(authorization_path,review_path,terminal_path):
    """Verify historical scope/links only; never freshness or launch permission."""
    auth,review,terminal=(read_original(p) for p in (authorization_path,review_path,terminal_path))
    require(auth.get("schema")==AUTH_SCHEMA and auth.get("action")==ACTION
            and auth.get("transaction_id")==TARGET,"Original authorization scope differs")
    require(auth.get("basis")=="delegated_maintenance_under_current_user_request"
            and auth.get("independent_human_xml_review") is False
            and auth.get("restored") is False and auth.get("launch_permitted_this_invocation") is False,
            "Original authorization claims exceed its scope")
    require(review.get("schema")=="metaclaw.hfss-operator-supersession-review/1"
            and review.get("transaction_id")==TARGET and review.get("approved") is True
            and Path(str(review.get("authorization_path",""))).resolve()==Path(authorization_path).resolve(),
            "Original review binding differs")
    require(terminal.get("schema")=="metamaxwell.host-global-hfss-active-config-terminal/v1"
            and terminal.get("transaction_id")==TARGET
            and terminal.get("status")=="operator_superseded_abandoned"
            and terminal.get("accepted_host_state") is True
            and terminal.get("restored") is False and terminal.get("user_config_mutated") is False
            and terminal.get("launch_permitted_this_invocation") is False,
            "Original terminal is not the completed bounded supersession")
    data=protocol()
    require(data.document_bytes(terminal.get("authorization"))==data.document_bytes(auth)
            and data.document_bytes(terminal.get("independent_tool_review"))==data.document_bytes(review),
            "Terminal does not retain the supplied original authorization/review")
    return {"schema":"metaclaw.hfss-operator-supersession-history/2","encoding":data.ENCODING,
            "status":"verified_historical_record","transaction_id":TARGET,
            "journal_mutated":False,"user_config_mutated":False,
            "launch_permitted_this_invocation":False,"native_execution_verified":False,
            "independent_human_xml_review":False}


def prepare(*args,**kwargs):
    raise ValueError("The completed original JSON operator transaction is read-only; prepare is retired")


def apply(*args,**kwargs):
    raise ValueError("The completed original JSON operator transaction is read-only; apply is retired")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("verify",))
    for name in ("authorization","review","terminal"):
        parser.add_argument("--"+name,type=Path,required=True)
    args=parser.parse_args()
    print(protocol().dumps(verify_retained(args.authorization,args.review,args.terminal)))


if __name__=="__main__":main()
