"""Bounded quantity AST evaluation. Expressions never execute source strings.

Scalar formulation initializers only. Named-axis dataset reductions and group
delay require a separate validated dataset interface and are rejected here.
"""
from fractions import Fraction
from . import units
from .records import RfDesignError, closed, finite_number, identifier

VERSION = '1.0.0'
MAX_NODES = 512


def evaluate_expression(expression, variables=None):
    variables = variables or {}
    visited = 0

    def evaluate(node, depth=0):
        nonlocal visited
        visited += 1
        if visited > MAX_NODES or depth > 32:
            raise RfDesignError('EXPRESSION_LIMIT', 'expression exceeds 512 nodes or depth 32')
        if not isinstance(node, dict):
            raise RfDesignError('INVALID_EXPRESSION', 'AST node must be an object')
        op = node.get('op')
        if op == 'literal':
            closed(node, 'expression', ('op', 'quantity'))
            q = units.validate_quantity(node['quantity'])
            return units.Q.of(q['value'], q['unit'], q['quantity_kind'])
        if op == 'ref':
            closed(node, 'expression', ('op', 'id'))
            identifier(node['id'], 'expression.id')
            if node['id'] not in variables:
                raise RfDesignError('UNBOUND_VARIABLE', 'unknown expression variable', node['id'])
            value = variables[node['id']]
            if not isinstance(value, units.Q):
                raise RfDesignError('INVALID_EXPRESSION', 'variables must be dimensional quantities')
            return value
        if op == 'pow':
            closed(node, 'expression', ('op', 'argument', 'exponent'))
            exponent = closed(node['exponent'], 'expression.exponent', ('numerator', 'denominator'))
            if any(type(exponent[k]) is not int for k in exponent) or not 1 <= exponent['denominator'] <= 1000 or abs(exponent['numerator']) > 1000:
                raise RfDesignError('INVALID_EXPONENT', 'bounded rational exponent required')
            return evaluate(node['argument'], depth+1)**Fraction(exponent['numerator'], exponent['denominator'])
        binary = {'add': lambda a,b: a+b, 'subtract': lambda a,b: a-b,
                  'multiply': lambda a,b: a*b, 'divide': lambda a,b: a/b}
        if op in binary:
            closed(node, 'expression', ('op', 'left', 'right'))
            return binary[op](evaluate(node['left'], depth+1), evaluate(node['right'], depth+1))
        unary = {'sqrt': lambda q: q.sqrt(), 'abs2': lambda q: q.abs2(),
                 'sin': units.sin, 'cos': units.cos, 'omega_from_frequency': units.omega_from_frequency}
        if op in unary:
            closed(node, 'expression', ('op', 'argument'))
            return unary[op](evaluate(node['argument'], depth+1))
        if op == 'log10':
            closed(node, 'expression', ('op', 'argument'))
            value = units.log10(evaluate(node['argument'], depth+1))
            return units.Q(value, units.DIMENSIONS['dimensionless'])
        if op == 'phase_error':
            closed(node, 'expression', ('op', 'left', 'right'))
            a, b = evaluate(node['left'], depth+1), evaluate(node['right'], depth+1)
            if a.kind != 'angle' or b.kind != 'angle':
                raise RfDesignError('UNIT_MISMATCH', 'phase_error requires two angles')
            return units.Q.of(units.phase_error(a.value, b.value), 'rad')
        raise RfDesignError('UNSUPPORTED_EXPRESSION', 'unknown or unsupported scalar operation', str(op))

    try:
        return evaluate(expression)
    except (OverflowError, ZeroDivisionError) as error:
        raise RfDesignError('INVALID_EXPRESSION_VALUE', str(error)) from None


def resolve_derived(variables, derived):
    """Resolve a named DAG with cycle/unbound checks and deterministic order."""
    resolved, active = dict(variables), set()
    if set(variables) & set(derived):
        raise RfDesignError('DUPLICATE_AUTHORITY', 'a derived variable cannot also be independently set')
    if len(derived) > 256:
        raise RfDesignError('EXPRESSION_LIMIT', 'at most 256 derived variables')

    def refs(node, depth=0):
        if depth > 32:
            raise RfDesignError('EXPRESSION_LIMIT', 'expression depth exceeds 32')
        if isinstance(node, dict):
            if node.get('op') == 'ref':
                yield node.get('id')
            for value in node.values():
                yield from refs(value, depth+1)
        elif isinstance(node, list):
            for value in node:
                yield from refs(value, depth+1)

    def resolve(name):
        identifier(name, 'derived.id')
        if name in resolved:
            return
        if name in active:
            raise RfDesignError('DERIVED_CYCLE', 'derived-variable cycle', name)
        if name not in derived:
            raise RfDesignError('UNBOUND_VARIABLE', 'unknown derived dependency', name)
        active.add(name)
        for dependency in sorted(set(refs(derived[name]))):
            resolve(dependency)
        resolved[name] = evaluate_expression(derived[name], resolved)
        active.remove(name)

    for name in sorted(derived):
        resolve(name)
    return resolved
