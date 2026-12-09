"""Lower closed manifest operations into scoped document edits."""

from __future__ import annotations

from .document import AedtDocument
from .model import EditAssertion, EditOperation


def apply_operations(document: AedtDocument, operations: tuple[EditOperation, ...]) -> None:
    for operation in operations:
        common = {"operation_id": operation.operation_id, "path": operation.selector.path}
        if operation.operation_type == "replace_text":
            document.replace_text(
                **common,
                old=operation.old or "",
                new=operation.new or "",
                expected_count=operation.expected_count or 0,
            )
        elif operation.operation_type == "replace_block":
            document.replace_block(**common, replacement=operation.replacement or "")
        elif operation.operation_type == "insert_before_block_end":
            document.insert_before_block_end(**common, text=operation.text or "")
        else:  # pragma: no cover - model validation makes this unreachable.
            raise AssertionError(operation.operation_type)


def evaluate_assertions(
    document: AedtDocument, assertions: tuple[EditAssertion, ...]
) -> list[dict[str, object]]:
    results: list[dict[str, object]] = []
    for assertion in assertions:
        common = {
            "assertion_id": assertion.assertion_id,
            "path": assertion.selector.path,
            "text": assertion.text,
        }
        if assertion.assertion_type == "text_count":
            results.append(
                document.assert_text_count(
                    **common, expected_count=assertion.expected_count or 0
                )
            )
        else:
            results.append(document.assert_text_absent(**common))
    return results
