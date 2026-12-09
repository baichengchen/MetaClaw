from __future__ import annotations

import pytest

from metaclaw_core.aedt_edit.document import AedtDocument, AedtDocumentError


def _payload(newline: bytes = b"\r\n") -> bytes:
    lines = [
        b"$begin 'AnsoftProject'",
        b"\t$begin 'HFSSModel'",
        b"\t\tName='Old'",
        b"\t\tNotes=$begin_cdata$ literal $begin 'Fake' and $end 'Fake' $end_cdata$",
        b"\t\t$begin 'Properties'",
        b"\t\t\tValue='one'",
        b"\t\t$end 'Properties'",
        b"\t$end 'HFSSModel'",
        b"$end 'AnsoftProject'",
    ]
    return newline.join(lines) + newline


def test_scoped_replace_preserves_crlf_and_opaque_appendix() -> None:
    appendix = b"$begin 'AllReferencedFilesForProject'\r\n\x00\xffopaque\r\n"
    document = AedtDocument(_payload() + appendix)
    document.replace_text(
        operation_id="rename",
        path=("AnsoftProject", "HFSSModel"),
        old="Name='Old'",
        new="Name='New'",
        expected_count=1,
    )
    assert document.payload.endswith(appendix)
    assert document.payload.count(b"\r\n") == _payload().count(b"\r\n") + appendix.count(b"\r\n")
    assert b"Name='New'" in document.payload


def test_duplicate_direct_child_path_and_wrong_match_count_fail_closed() -> None:
    duplicate = _payload().replace(
        b"\t$end 'HFSSModel'",
        b"\t\t$begin 'Properties'\r\n\t\t\tValue='two'\r\n\t\t$end 'Properties'\r\n\t$end 'HFSSModel'",
    )
    document = AedtDocument(duplicate)
    with pytest.raises(AedtDocumentError, match="resolved 2 times"):
        document.select(("AnsoftProject", "HFSSModel", "Properties"))
    with pytest.raises(AedtDocumentError, match="matched 1 times; expected 2"):
        document.replace_text(
            operation_id="bad-count",
            path=("AnsoftProject", "HFSSModel"),
            old="Name='Old'",
            new="Name='New'",
            expected_count=2,
        )


def test_mismatched_or_unterminated_blocks_are_refused() -> None:
    with pytest.raises(AedtDocumentError):
        AedtDocument(_payload().replace(b"$end 'HFSSModel'", b"$end 'Wrong'"))
    with pytest.raises(AedtDocumentError):
        AedtDocument(_payload().replace(b"$end 'AnsoftProject'\r\n", b""))
