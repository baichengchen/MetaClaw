"""Fail-closed native dispatch reservations; no ticket creation or renewal API.

The runtime reads a locally provisioned authorization. Client campaign budgets
are ceilings, never authorization. SQLite job captures retain full reservations,
including failed/interrupted launches; unused reservations are not refunded.
"""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import math

SCHEMA = 'metahz.rfic-native-ticket/1'
FIELDS = {'schema', 'ticket_id', 'state', 'allocation_reference', 'issued_by',
          'starts_at', 'deadline', 'total_seconds', 'reserve_seconds',
          'max_native_attempts', 'design_ids'}


class TicketBlocked(RuntimeError):
    """No applicable unconsumed authorization exists."""


def instant(value):
    if not isinstance(value, str):
        raise TicketBlocked('Ticket time must be an explicit timezone timestamp')
    try:
        result = datetime.fromisoformat(value.replace('Z', '+00:00'))
    except ValueError as exc:
        raise TicketBlocked('Invalid ticket timestamp') from exc
    if result.tzinfo is None:
        raise TicketBlocked('Ticket timestamp requires a timezone')
    return result.astimezone(timezone.utc)


def validate(ticket, *, now=None):
    now = now or datetime.now(timezone.utc)
    if not isinstance(ticket, dict) or set(ticket) != FIELDS or ticket.get('schema') != SCHEMA:
        raise TicketBlocked('Missing or invalid server-owned native ticket; dispatch is disabled')
    for key in ('ticket_id', 'allocation_reference', 'issued_by'):
        if not isinstance(ticket[key], str) or not ticket[key].strip() or len(ticket[key]) > 512:
            raise TicketBlocked('Native ticket requires explicit authorization provenance')
    if ticket['state'] != 'active':
        raise TicketBlocked('Native ticket is closed; it cannot be reset by a new request or resume')
    for key in ('total_seconds', 'reserve_seconds', 'max_native_attempts'):
        value = ticket[key]
        if type(value) is not int or value < (0 if key == 'reserve_seconds' else 1):
            raise TicketBlocked('Native ticket requires bounded integer resources')
    if ticket['reserve_seconds'] >= ticket['total_seconds']:
        raise TicketBlocked('Native ticket has no spendable allowance')
    designs = ticket['design_ids']
    if not isinstance(designs, list) or not designs or any(
            not isinstance(x, str) or x not in ('design_monolithic_on_die', 'design_single_die_aip') for x in designs
            ) or len(set(designs)) != len(designs):
        raise TicketBlocked('Native ticket has invalid design scope')
    start, end = instant(ticket['starts_at']), instant(ticket['deadline'])
    if not start <= now < end or end <= start:
        raise TicketBlocked('Native ticket is not live or has expired; no new allowance was created')
    return (end - now).total_seconds()


def reserve(ticket, prior_reservations, design_id, budget, *, now=None):
    remaining_wall = validate(ticket, now=now)
    if design_id not in ticket['design_ids']:
        raise TicketBlocked('Native ticket does not authorize this design')
    seconds, attempts = budget.get('wall_seconds'), budget.get('max_native_attempts')
    if type(seconds) is not int or type(attempts) is not int or seconds <= 0 or attempts <= 0:
        raise TicketBlocked('Native dispatch requires positive integer resource ceilings')
    # Fifteen seconds covers launch/collection inside, never beyond, the ticket.
    requested_seconds = seconds + 15
    used_seconds = used_attempts = 0
    for prior in prior_reservations:
        if not isinstance(prior, dict) or prior.get('ticket', {}).get('ticket_id') != ticket['ticket_id']:
            continue
        if prior['ticket'] != ticket:
            raise TicketBlocked('A consumed ticket was modified; its original terms cannot be reset')
        for key in ('reserved_seconds', 'reserved_native_attempts'):
            if type(prior.get(key)) is not int or prior[key] <= 0:
                raise TicketBlocked('Invalid durable native reservation')
        used_seconds += prior['reserved_seconds']
        used_attempts += prior['reserved_native_attempts']
    if used_seconds + requested_seconds + ticket['reserve_seconds'] > ticket['total_seconds']:
        raise TicketBlocked('Native ticket aggregate wall allowance is exhausted')
    if used_attempts + attempts > ticket['max_native_attempts']:
        raise TicketBlocked('Native ticket aggregate attempt allowance is exhausted')
    if requested_seconds + ticket['reserve_seconds'] > remaining_wall:
        raise TicketBlocked('Native ticket deadline cannot accommodate this dispatch and its reserve')
    return {'ticket': deepcopy(ticket), 'design_id': design_id,
            'reserved_seconds': requested_seconds, 'reserved_native_attempts': attempts,
            'charge_policy': 'full_reservation_no_automatic_refund'}


def remaining_dispatch_seconds(reservation, *, now=None):
    if not isinstance(reservation, dict) or 'ticket' not in reservation:
        raise TicketBlocked('Native worker requires the server-owned reservation')
    ticket = reservation['ticket']
    wall = validate(ticket, now=now) - ticket['reserve_seconds']
    allocated = reservation.get('reserved_seconds')
    if type(allocated) is not int or allocated <= 0 or not math.isfinite(wall) or wall <= 0:
        raise TicketBlocked('Native worker reservation is exhausted')
    return min(float(allocated), wall)
