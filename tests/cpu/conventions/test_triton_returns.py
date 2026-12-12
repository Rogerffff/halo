"""Every Triton function in halo/ returns from one place, its last statement. Triton's frontend generates a constexpr
``if``'s taken branch and then the code past the ``if``, so a return inside the branch sits beside every later return,
and returns of two dtypes fail the kernel's compile, on a GPU alone: the CPU tests run no Triton frontend."""

import ast

import pytest

from tests.common.repo import REPO_ROOT


def _is_triton_function(node: ast.AST) -> bool:
    if not isinstance(node, ast.FunctionDef):
        return False
    decorators = (
        decorator.func if isinstance(decorator, ast.Call) else decorator for decorator in node.decorator_list
    )
    return any(ast.unparse(decorator) in ("triton.jit", "jit") for decorator in decorators)


def _returns(function: ast.FunctionDef) -> list[ast.Return]:
    """``function``'s own returns, those of functions nested in it left out."""
    found, pending = [], list(function.body)
    while pending:
        node = pending.pop()
        if isinstance(node, ast.Return):
            found.append(node)
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            pending.extend(ast.iter_child_nodes(node))
    return found


def _early_returns(tree: ast.Module) -> tuple[list[str], int]:
    """Each Triton function's return other than its last statement, as ``"name, line N"``, and the functions seen."""
    offences, functions = [], 0
    for node in ast.walk(tree):
        if not _is_triton_function(node):
            continue
        functions += 1
        early = sorted(ret.lineno for ret in _returns(node) if ret is not node.body[-1])
        offences += [f"{node.name}, line {line}" for line in early]
    return offences, functions


def _sweep() -> tuple[dict[str, list[str]], int]:
    offences, functions = {}, 0
    for path in sorted((REPO_ROOT / "halo").rglob("*.py")):
        found, seen = _early_returns(ast.parse(path.read_text(encoding="utf-8")))
        functions += seen
        if found:
            offences[path.relative_to(REPO_ROOT).as_posix()] = found
    return offences, functions


_OFFENCES, _FUNCTION_COUNT = _sweep()


def test_every_triton_function_returns_once_at_its_end():
    assert not _OFFENCES, (
        "assign the value in each branch and return it once, as the function's last statement: Triton generates a "
        f"constexpr branch and the code past it, so their returns must agree in dtype: {_OFFENCES}"
    )


def test_the_sweep_sees_the_triton_functions():
    assert _FUNCTION_COUNT > 100, f"only {_FUNCTION_COUNT} Triton functions found"


@pytest.mark.parametrize(
    ("source", "offences"),
    [
        ("@triton.jit\ndef f(x, S: tl.constexpr):\n    if S:\n        return x\n    return x + 1\n", ["f, line 4"]),
        ("@jit\ndef f(x, S):\n    if S:\n        return x\n    else:\n        return x\n", ["f, line 4", "f, line 6"]),
        (
            "@triton.jit(do_not_specialize=['n'])\ndef f(x, n):\n    for i in range(n):\n        return x\n    return x\n",
            ["f, line 4"],
        ),
        ("@triton.jit\ndef f(x, S: tl.constexpr):\n    y = x if S else x + 1\n    return y\n", []),
        ("@triton.jit\ndef f(x):\n    def g(y):\n        return y\n    return g(x)\n", []),
        ("def f(x, S):\n    if S:\n        return x\n    return x + 1\n", []),
    ],
    ids=[
        "return in a constexpr branch",
        "return in each branch",
        "return in a loop",
        "one return",
        "nested def",
        "not Triton",
    ],
)
def test_each_early_return_is_flagged(source, offences):
    assert _early_returns(ast.parse(source))[0] == offences


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
