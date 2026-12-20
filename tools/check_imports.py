"""Import check for a submission file.

The grader refuses a submission whose file imports a module it does not allow,
and it reads every import form, including an __import__ call inside a branch
that never runs. This lists the modules a file imports (import, from-import and
__import__ with a constant name) and fails when any of them is missing from a
reference file the grader accepted (by default solution/estimator.py).

Usage:
    python tools/check_imports.py CANDIDATE.py [REFERENCE.py]
"""
import ast
import os
import sys


def imported_modules(path):
    with open(path) as fh:
        tree = ast.parse(fh.read())
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            found.add(node.module or "")
        elif (isinstance(node, ast.Call) and getattr(node.func, "id", None) == "__import__"
              and node.args and isinstance(node.args[0], ast.Constant)):
            found.add(node.args[0].value)
    return found


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    here = os.path.dirname(os.path.abspath(__file__))
    candidate = sys.argv[1]
    reference = sys.argv[2] if len(sys.argv) > 2 else os.path.join(here, "..", "solution", "estimator.py")
    got, allowed = imported_modules(candidate), imported_modules(reference)
    extra = sorted(got - allowed)
    print(f"{candidate}: imports {sorted(got)}")
    print(f"accepted reference {reference}: {sorted(allowed)}")
    print("extra imports:", ", ".join(extra) if extra else "none")
    sys.exit(1 if extra else 0)


if __name__ == "__main__":
    main()
