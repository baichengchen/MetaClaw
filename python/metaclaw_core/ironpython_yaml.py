"""Generate a writer-only Python 2.7 projection of the canonical YAML codec.

This module is build tooling, not an alternative parser.  It selects the actual
canonical serializer AST and lowers unsupported syntax/runtime operations.
The generated writer accepts only the canonical bounded data model.
"""
from __future__ import annotations

import ast
from pathlib import Path


class _Python27(ast.NodeTransformer):
    def visit_FunctionDef(self, node):
        node = self.generic_visit(node)
        node.args.args += node.args.kwonlyargs
        node.args.defaults += node.args.kw_defaults
        node.args.kwonlyargs, node.args.kw_defaults = [], []
        return node

    def visit_Nonlocal(self, node):
        if node.names != ['count']:
            raise ValueError('Unexpected canonical writer nonlocal')
        return None

    def visit_Name(self, node):
        if node.id == 'count':
            return ast.copy_location(ast.Subscript(ast.Name('_count', ast.Load()), ast.Constant(0), node.ctx), node)
        return node

    def visit_Assign(self, node):
        # The one closure counter must exist before tuple assignment.
        if any(isinstance(n, ast.Name) and n.id == 'count' for target in node.targets for n in ast.walk(target)):
            return [ast.Assign([ast.Name('_count', ast.Store())], ast.List([ast.Constant(0)], ast.Load())), self.generic_visit(node)]
        return self.generic_visit(node)

    def visit_Raise(self, node):
        node = self.generic_visit(node)
        node.cause = None
        return node

    def visit_Call(self, node):
        node = self.generic_visit(node)
        if isinstance(node.func, ast.Attribute) and node.func.attr == 'fullmatch':
            node.func = ast.Attribute(node.func.value, 'match', ast.Load())
        if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name) and node.func.value.id == 'math' and node.func.attr == 'isfinite':
            node.func = ast.Name('_isfinite', ast.Load())
        if isinstance(node.func, ast.Name) and node.func.id == 'isinstance' and len(node.args) == 2 and isinstance(node.args[1], ast.Name) and node.args[1].id == 'str':
            node.args[1] = ast.Name('_string_types', ast.Load())
        return node

    def visit_Compare(self, node):
        node = self.generic_visit(node)
        if len(node.ops) == 1 and isinstance(node.ops[0], ast.Is) and isinstance(node.comparators[0], ast.Name) and node.comparators[0].id == 'int':
            node.ops[0] = ast.In()
            node.comparators[0] = ast.Name('_integer_types', ast.Load())
        return node

    def visit_List(self, node):
        node = self.generic_visit(node)
        if any(isinstance(item, ast.Starred) for item in node.elts):
            parts = [ast.Call(ast.Name('list', ast.Load()), [item.value], []) if isinstance(item, ast.Starred) else ast.List([item], ast.Load()) for item in node.elts]
            result = parts[0]
            for part in parts[1:]:
                result = ast.BinOp(result, ast.Add(), part)
            return result
        return node


def writer_source() -> str:
    source = Path(__file__).with_name('yaml_io.py').read_text(encoding='utf-8')
    selected = []
    names = {'MAX_BYTES', 'MAX_DEPTH', 'MAX_NODES', '_INT', '_FLOAT', '_NONFINITE'}
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id in names for t in node.targets):
            selected.append(node)
        elif isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in {'YamlError', '_scalar', '_quote', '_string', 'dumps'}:
            selected.append(node)
    projected = ast.fix_missing_locations(_Python27().visit(ast.Module(selected, type_ignores=[])))
    header = '''from __future__ import unicode_literals
import math
import re
try:
    _string_types = (basestring,)
    _integer_types = (int, long)
except NameError:
    _string_types = (str,)
    _integer_types = (int,)
def _isfinite(value):
    return not math.isnan(value) and not math.isinf(value)
'''
    return header + ast.unparse(projected) + '\n'
