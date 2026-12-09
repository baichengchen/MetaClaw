from datetime import datetime, timedelta, timezone
import pytest
from metaclaw_core.rfdesign import native_ticket as tickets

NOW = datetime(2026, 10, 2, 20, tzinfo=timezone.utc)
DESIGN = 'design_monolithic_on_die'
BUDGET = {'wall_seconds': 240, 'max_native_attempts': 4}


def ticket(now=NOW):
    return {'schema': tickets.SCHEMA, 'ticket_id': 'synthetic-test-only',
            'state': 'active', 'allocation_reference': 'unit test; no solver execution',
            'issued_by': 'test fixture', 'starts_at': (now-timedelta(seconds=1)).isoformat(),
            'deadline': (now+timedelta(hours=1)).isoformat(), 'total_seconds': 1000,
            'reserve_seconds': 100, 'max_native_attempts': 12, 'design_ids': [DESIGN]}


@pytest.mark.parametrize('change', [{}, {'state': 'exhausted'}, {'deadline': NOW.isoformat()},
    {'starts_at': '2026-10-02T20:00:00'}, {'total_seconds': True}, {'design_ids': [{}]},
    {'allocation_reference': ''}])
def test_no_ticket_or_invalid_authorization_cannot_dispatch(change):
    value = dict(ticket(), **change) if change else None
    with pytest.raises(tickets.TicketBlocked):
        tickets.reserve(value, [], DESIGN, BUDGET, now=NOW)


def test_failure_and_restart_keep_full_reservation_and_cannot_change_terms():
    value = ticket()
    first = tickets.reserve(value, [], DESIGN, BUDGET, now=NOW)
    second = tickets.reserve(value, [first], DESIGN, BUDGET, now=NOW)
    third = tickets.reserve(value, [first, second], DESIGN, BUDGET, now=NOW)
    with pytest.raises(tickets.TicketBlocked, match='aggregate'):
        tickets.reserve(value, [first, second, third], DESIGN, BUDGET, now=NOW)
    with pytest.raises(tickets.TicketBlocked, match='modified'):
        tickets.reserve(dict(value, total_seconds=2000), [first], DESIGN, BUDGET, now=NOW)
    with pytest.raises(tickets.TicketBlocked, match='design'):
        tickets.reserve(value, [], 'design_single_die_aip', BUDGET, now=NOW)


def test_worker_preserves_deadline_and_reporting_reserve():
    value = ticket()
    reserved = tickets.reserve(value, [], DESIGN, BUDGET, now=NOW)
    assert tickets.remaining_dispatch_seconds(reserved, now=NOW) == 255
    assert tickets.remaining_dispatch_seconds(reserved, now=NOW+timedelta(seconds=3400)) == 100
    with pytest.raises(tickets.TicketBlocked):
        tickets.remaining_dispatch_seconds(reserved, now=NOW+timedelta(seconds=3500))
    with pytest.raises(tickets.TicketBlocked, match='deadline'):
        tickets.reserve(value, [], DESIGN, BUDGET, now=NOW+timedelta(seconds=3400))
