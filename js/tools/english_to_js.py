"""Translate textnorm_en.py, the English rules of ViVút Pro, to JavaScript, for build_pro_text.py.

They are functions and not a table as the Vietnamese ones, so this knows more of Python than python_to_js.py: functions
inside of functions, patterns that are put together from constants of a function, ranges, ``break``, a list in the place of
a truth value. ``BY_HAND`` are the functions that js/src/pro/signs.js has instead.
"""
from __future__ import annotations

import ast
import inspect
import re

import python_to_js

BY_HAND = ("_clean",)
RESERVED = set("case catch default delete do export extends function instanceof let new super switch this throw typeof var void".split())
FROM_PYTHON = ("r", "sub", "search", "match", "fullmatch", "findall", "splitAt", "has", "get", "sum", "any", "all", "zip", "enumerate", "isdisjoint",
               *python_to_js.HELPERS)
FROM_SIGNS = ("_clean", "partition", "rpartition", "range", "divmod")


class Translator(python_to_js.Translator):
    def __init__(self, module, source: str):
        super().__init__(module, source)
        for x in ast.walk(self.tree):
            if isinstance(x, ast.Name) and x.id in RESERVED:
                x.id += "_"
        self.texts: dict[str, str] = {}  # constants of the present function that are text
        functions = [n for n in self.tree.body if isinstance(n, ast.FunctionDef)]
        self.inner = {f.name for n in functions for f in ast.walk(n) if isinstance(f, ast.FunctionDef) and f is not n}
        self.inner |= {x.target.id for n in functions for x in ast.walk(n) if isinstance(x, ast.For) and ast.unparse(x.iter) == "_STEPS"}

    def constant(self, node):
        try:
            return eval(compile(ast.Expression(node), "", "eval"), {**vars(self.module), **self.texts, "__builtins__": {"len": len}})
        except (AttributeError, IndexError, KeyError, NameError, SyntaxError, TypeError, ValueError):
            return None

    # -- statements --------------------------------------------------------------------------------
    def body(self, nodes, pad: str, known: set[str]) -> str:
        out = ""
        for n in nodes:
            if isinstance(n, ast.FunctionDef):
                before, texts = self.lists, dict(self.texts)
                for name in {a.arg for a in n.args.args} | python_to_js.assigned(n.body):
                    self.texts.pop(name, None)
                out += "".join(f"{pad}{line}\n" for line in self.function(n).splitlines())
                self.lists, self.texts = before, texts
            elif isinstance(n, (ast.Break, ast.Continue)):
                out += f"{pad}{type(n).__name__.lower()};\n"
            elif isinstance(n, ast.Assign) and self.is_piece(n):
                self.texts[n.targets[0].id] = self.constant(n.value)
                if self.is_said(n.targets[0].id):
                    out += super().body([n], pad, known)
            elif isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Subscript) and isinstance(n.targets[0].slice, ast.Slice):
                place = n.targets[0]  # groups[-2:] = [...]
                if place.slice.upper or not isinstance(n.value, ast.List):
                    self.fail(n, "to put a list there")
                out += f"{pad}{self.expr(place.value)}.splice({self.expr(place.slice.lower)}, Infinity, {', '.join(map(self.expr, n.value.elts))});\n"
            else:
                out += super().body([n], pad, known)
        return out

    def is_piece(self, n: ast.Assign) -> bool:
        """Whether a name of the function stands for a text that is always the same, as a piece of patterns does."""
        return isinstance(n.targets[0], ast.Name) and isinstance(self.constant(n.value), str) and n.targets[0].id not in self.moving

    def is_said(self, name: str) -> bool:
        """Whether a text is also needed as such, outside of patterns."""
        inside = {id(x) for c in ast.walk(self.now) if isinstance(c, ast.JoinedStr) for x in ast.walk(c)}
        return any(isinstance(x, ast.Name) and x.id == name and isinstance(x.ctx, ast.Load) and id(x) not in inside for x in ast.walk(self.now))

    def function(self, n: ast.FunctionDef) -> str:
        outer = getattr(self, "now", None), getattr(self, "moving", set())
        names = [t.id for x in ast.walk(n) if isinstance(x, (ast.Assign, ast.AugAssign, ast.For)) for t in ast.walk(x.targets[0] if isinstance(x, ast.Assign) else x.target)
                 if isinstance(t, ast.Name)]
        self.now, self.moving = n, {name for name in names if names.count(name) > 1}  # what gets another value later is no constant
        if outer[0] is None:
            self.texts = {}
        out = super().function(n)
        self.now, self.moving = outer
        return out

    # -- expressions -------------------------------------------------------------------------------
    def e_BoolOp(self, n):
        if not any(self.is_list(v) for v in n.values[:-1]):
            return super().e_BoolOp(n)
        sign = " && " if isinstance(n.op, ast.And) else " || "
        return sign.join(f"({self.test(v)})" if isinstance(v, (ast.BoolOp, ast.IfExp)) else self.test(v) for v in n.values)

    def e_Subscript(self, n):
        if isinstance(n.slice, ast.Compare):  # one of two
            return f"{self.side(n.value)}[Number({self.expr(n.slice)})]"
        return super().e_Subscript(n)

    def e_Call(self, n):
        f, args, names = n.func, n.args, {k.arg: k.value for k in n.keywords}
        if isinstance(f, ast.Name):
            if f.id == "max" and set(names) == {"default"}:
                return f"Math.max({self.expr(names['default'])}, ...{self.expr(args[0])})"
            if f.id == "map" and isinstance(args[0], ast.Name) and args[0].id == "len":
                return f"[...{self.side(args[1])}].map((x) => x.length)"
            if f.id in ("range", "divmod") or f.id in self.inner:
                return f"{f.id}({', '.join(map(self.expr, args))})"
        elif isinstance(f, ast.Attribute) and f.attr in ("partition", "rpartition"):
            return f"{f.attr}({self.expr(f.value)}, {self.expr(args[0])})"
        return super().e_Call(n)


def module_text(module) -> str:
    source = inspect.getsource(module)
    t = Translator(module, source)
    functions = {n.name: n for n in t.tree.body if isinstance(n, ast.FunctionDef)}
    names = [x.id for n in t.tree.body if isinstance(n, (ast.Assign, ast.AnnAssign)) for x in ast.walk(n.targets[0] if isinstance(n, ast.Assign) else n.target)
             if isinstance(x, ast.Name)]
    steps = [f.__name__ for f in module._STEPS]
    code, needed = {}, [name for name in functions if not name.startswith("_")] + steps
    while needed:
        name = needed.pop()
        if name in code or name not in functions or name in BY_HAND:
            continue
        code[name] = t.function(functions[name])
        needed += [x.id for x in ast.walk(functions[name]) if isinstance(x, ast.Name)]
    text = "\n".join(code[name] for name in functions if name in code)
    used = set(re.findall(r"\w+", text))
    constants = "".join(f"const {name} = {t.value(name)};\n" for name in dict.fromkeys(names) if name in used and name != "_STEPS")
    imports = "".join(
        f'import {{ {", ".join(found)} }} from "{place}";\n' for place, all_ in (("../text/python.js", FROM_PYTHON), ("./signs.js", FROM_SIGNS))
        if (found := [n for n in all_ if re.search(rf"(?:(?<=\.\.\.)|(?<![\w.])){n}\(", constants + text)]))
    public = ", ".join(name for name in functions if not name.startswith("_"))
    return ("// Made by js/tools/build_pro_text.py from textnorm_en.py. Change the rules there, not here.\n"
            f"{imports}\n{constants}\n{text}\nconst _STEPS = [{', '.join(steps)}];\n\nexport {{ {public} }};\n")
