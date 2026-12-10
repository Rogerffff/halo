"""Readers of an upstream forward a patch copies and of its copy, for the tests that hold the two to differ only where
the patch means them to: the parameters, the decorators and the statements, each unparsed with every argument."""

import ast
import inspect
import textwrap


def function_node(function) -> ast.FunctionDef:
    """``function``'s definition, read from its source (a decorated function's own, decorators included)."""
    return ast.parse(textwrap.dedent(inspect.getsource(function))).body[0]


def signature(node: ast.FunctionDef) -> tuple:
    """Parameter names by kind, their defaults and the ``*`` and ``**`` names, annotations aside."""
    args = node.args
    names = [[arg.arg for arg in group] for group in (args.posonlyargs, args.args, args.kwonlyargs)]
    defaults = [ast.unparse(d) for d in args.defaults + [d for d in args.kw_defaults if d is not None]]
    return names, defaults, args.vararg and args.vararg.arg, args.kwarg and args.kwarg.arg


def decorators(node: ast.FunctionDef) -> list[str]:
    return [ast.unparse(decorator) for decorator in node.decorator_list]


def statements(node: ast.FunctionDef) -> list[ast.stmt]:
    """The body past the docstring."""
    body = node.body
    if (
        isinstance(body[0], ast.Expr)
        and isinstance(body[0].value, ast.Constant)
        and isinstance(body[0].value.value, str)
    ):
        return body[1:]
    return body


def unparsed(nodes: list[ast.stmt]) -> list[str]:
    return [ast.unparse(node) for node in nodes]
