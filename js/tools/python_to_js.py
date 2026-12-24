"""Translate textnorm_vi_rules.py to JavaScript: its constants, its functions and its list of rules.

build_text.py calls ``module_text``. Only the small part of Python that the rules use is known here:
functions with assignments, if, for and return; lambdas, comprehensions, f-strings and conditional
expressions; the methods of strings and matches in METHODS and HELPERS; re.sub, search, match,
fullmatch, findall, split and compile. Anything else stops the build with the line it stands in, so
that a rule can never be lost or changed silently. js/src/text/python.js has what the result needs.
"""
from __future__ import annotations

import ast
import itertools
import json
import math
import re
import re._constants as C
import re._parser as P

# -- regular expressions ---------------------------------------------------------------------------
# In JavaScript \w and \b know only ASCII, and (?i:...) for a part of a pattern is too new. WORD stands
# for the letters and digits of \w inside [...], BOUNDARY for a \b that needs both sides checked;
# python.js puts them in.

WORD, BOUNDARY = "\ue000", "\ue001"
IGNORE = re.IGNORECASE
FLAGS = ((re.IGNORECASE, "i"), (re.MULTILINE, "m"), (re.DOTALL, "s"))
CLASSES = {C.CATEGORY_DIGIT: r"\d", C.CATEGORY_NOT_DIGIT: r"\D", C.CATEGORY_SPACE: r"\s", C.CATEGORY_NOT_SPACE: r"\S"}


def is_word(c: int) -> bool:
    return chr(c).isalnum() or c == 95


def char(c: int, special: str = "\\]^-") -> str:
    s = chr(c)
    return "\\" + s if s in special else {"\n": "\\n", "\t": "\\t", "\r": "\\r"}.get(s, s)


def literal(c: int) -> str:
    return char(c, "\\^$.*+?()[]{}|/")


def cases(c: int) -> list[int]:
    s = chr(c)
    return sorted({c, *(ord(x) for x in (s.lower(), s.upper()) if len(x) == 1)})


def members(items, ignore: bool) -> str:
    out = ""
    for op, av in items:
        if op is C.LITERAL:
            out += "".join(char(c) for c in (cases(av) if ignore else [av]))
        elif op is C.RANGE:
            out += f"{char(av[0])}-{char(av[1])}"
            if ignore:
                other = sorted({x for c in range(av[0], av[1] + 1) for x in cases(c)} - set(range(av[0], av[1] + 1)))
                while other:
                    n = next((i for i in range(1, len(other)) if other[i] != other[0] + i), len(other))
                    out += char(other[0]) + (f"-{char(other[n - 1])}" if n > 1 else "")
                    other = other[n:]
        elif op is C.CATEGORY:
            out += {**CLASSES, C.CATEGORY_WORD: WORD}[av]
        else:
            raise ValueError(op)
    return out


def item_kind(op, av) -> set[str]:
    """What a character can be: a word character (W), another one (N)."""
    if op is C.LITERAL:
        return {"W" if is_word(av) else "N"}
    if op is C.IN:
        if av[0][0] is C.NEGATE:
            return {"N"} if (C.CATEGORY, C.CATEGORY_WORD) in av else {"W", "N"}
        out = set()
        for o, a in av:
            if o is C.LITERAL:
                out.add("W" if is_word(a) else "N")
            elif o is C.RANGE:
                out |= {"W" if is_word(c) else "N" for c in range(a[0], a[1] + 1)}
            elif a in (C.CATEGORY_DIGIT, C.CATEGORY_WORD):
                out.add("W")
            else:
                out.add("N")
        return out
    return {"W", "N"}


def edge(items, last: bool) -> set[str]:
    """The kinds of the first (last) character of a match; "" if it can be empty."""
    out = set()
    for op, av in reversed(items) if last else items:
        if op in (C.MAX_REPEAT, C.MIN_REPEAT):
            kinds = edge(list(av[2]), last) | ({""} if av[0] == 0 else set())
        elif op is C.SUBPATTERN:
            kinds = edge(list(av[3]), last)
        elif op is C.BRANCH:
            kinds = set().union(*(edge(list(x), last) for x in av[1]))
        elif op in (C.ASSERT, C.ASSERT_NOT, C.AT):
            continue
        elif op is C.GROUPREF:
            kinds = {"W", "N", ""}
        else:
            kinds = item_kind(op, av)
        out |= kinds - {""}
        if "" not in kinds:
            return out
    return out | {""}


def sequence(items, ignore: bool, names: dict[int, str]) -> str:
    items, out = list(items), ""
    for i, (op, av) in enumerate(items):
        if op is C.LITERAL:
            found = cases(av) if ignore else [av]
            out += literal(av) if len(found) == 1 else f"[{''.join(map(char, found))}]"
        elif op is C.NOT_LITERAL:
            out += f"[^{''.join(map(char, cases(av) if ignore else [av]))}]"
        elif op is C.ANY:
            out += "."
        elif op is C.IN:
            negate = av[0][0] is C.NEGATE
            rest = av[1:] if negate else av
            if len(rest) == 1 and rest[0][0] is C.CATEGORY and rest[0][1] in CLASSES:
                name = CLASSES[rest[0][1]]
                out += name.swapcase() if negate else name
            elif (C.CATEGORY, C.CATEGORY_NOT_WORD) in rest:
                if len(rest) == 1:
                    out += f"[^{WORD}]" if not negate else f"[{WORD}]"
                elif negate:  # [^\W\d_]: a letter
                    others = members([x for x in rest if x != (C.CATEGORY, C.CATEGORY_NOT_WORD)], ignore)
                    out += f"(?![{others}])[{WORD}]"
                else:
                    raise ValueError("\\W with other characters")
            else:
                out += f"[{'^' if negate else ''}{members(rest, ignore)}]"
        elif op in (C.MAX_REPEAT, C.MIN_REPEAT):
            low, high, item = av
            body = sequence(item, ignore, names)
            single = len(item) == 1 and item[0][0] in (C.LITERAL, C.IN, C.ANY, C.NOT_LITERAL) and not body.startswith("(?!")
            single = single or len(item) == 1 and item[0][0] is C.SUBPATTERN and body.startswith("(") and item[0][1][0] is not None
            count = {(0, 1): "?", (0, C.MAXREPEAT): "*", (1, C.MAXREPEAT): "+"}.get((low, high))
            count = count or (f"{{{low}}}" if low == high else f"{{{low},{'' if high is C.MAXREPEAT else high}}}")
            out += (body if single else f"(?:{body})") + count + ("?" if op is C.MIN_REPEAT else "")
        elif op is C.SUBPATTERN:
            group, add, _, item = av
            body = sequence(item, ignore or bool(add & IGNORE), names)
            out += f"(?<{names[group]}>{body})" if group in names else f"(?:{body})" if group is None else f"({body})"
        elif op is C.BRANCH:
            body = "|".join(sequence(x, ignore, names) for x in av[1])
            out += body if len(items) == 1 else f"(?:{body})"
        elif op in (C.ASSERT, C.ASSERT_NOT):
            out += f"(?{'<' if av[0] < 0 else ''}{'=' if op is C.ASSERT else '!'}{sequence(av[1], ignore, names)})"
        elif op is C.GROUPREF:
            out += f"(?:\\{av})"
        elif op is C.AT:
            if av is C.AT_BOUNDARY:
                right, left = edge(items[i + 1:], False), edge(items[:i], True)
                if right == {"W"}:
                    out += f"(?<![{WORD}])"
                elif left == {"W"}:
                    out += f"(?![{WORD}])"
                elif right == {"N"}:
                    out += f"(?<=[{WORD}])"
                elif left == {"N"}:
                    out += f"(?=[{WORD}])"
                else:
                    out += BOUNDARY
            else:
                out += {C.AT_BEGINNING: "^", C.AT_END: "$", C.AT_BEGINNING_STRING: "^", C.AT_END_STRING: "$"}[av]
        else:
            raise ValueError(op)
    return out


def regex(pattern: str, flags: int = 0) -> tuple[str, str]:
    """The source and the flags for new RegExp."""
    tree = P.parse(pattern, flags)
    names = {i: n for n, i in tree.state.groupdict.items()}
    found = tree.state.flags | flags
    return sequence(tree, False, names), "g" + "".join(letter for f, letter in FLAGS if found & f)


# -- shapes ----------------------------------------------------------------------------------------
# Every match of a pattern has one of a few stretches of one to three characters: "kg" or "km", or "0/0" for a date.
# A text without any of them need not be searched, and the pattern not even be built, which takes most of the time of a
# first sentence. A digit counts as "0" and white space as " "; python.js does the same with the text. Where a pattern
# ignores the difference between small and capital letters, they are small, and a text has both of its forms there.

SPACES = "\t\n\v\f\r \xa0\u1680\u2028\u2029\u202f\u205f\u3000\ufeff" + "".join(map(chr, range(0x2000, 0x200B)))  # \s in JavaScript
MOST = 90  # stretches in one set
AS_WRITTEN, SMALL = 1, 2  # letters; 0 for characters without a small and a capital form
Step = tuple[set[str], int, bool]  # the characters at one place, which letters they are, and whether the place can be missing


def shape_of(c: str) -> str:
    return "0" if c in "0123456789" else " " if c in SPACES else c


def place(op, av, ignore: bool) -> tuple[set[str], int] | None:
    """The characters that an item stands for, if these are few."""
    if op is not C.LITERAL and (op is not C.IN or av[0][0] is C.NEGATE):
        return None
    found: set[str] = set()
    for o, a in [(op, av)] if op is C.LITERAL else av:
        if o is C.LITERAL:
            found.add(chr(a))
        elif o is C.RANGE and a[1] - a[0] < 40:
            found |= {chr(c) for c in range(a[0], a[1] + 1)}
        elif o is C.CATEGORY and a in (C.CATEGORY_DIGIT, C.CATEGORY_SPACE):
            found.add("0" if a is C.CATEGORY_DIGIT else " ")
        else:
            return None
    letters = {c for c in found if c.lower() != c or c.upper() != c}
    if ignore and any(len(c.upper()) > 1 or c.upper().lower() != c.lower() for c in letters):
        return None  # "\xb5" is also the small form of a Greek letter
    return {shape_of(c.lower() if ignore else c) for c in found}, (SMALL if ignore else AS_WRITTEN) if letters else 0


def border(items, ignore: bool, last: bool) -> tuple[set[str], int] | None:
    """The characters with which a part begins (ends), if it cannot be empty and these are few."""
    for op, av in reversed(list(items)) if last else items:
        if op in (C.AT, C.ASSERT, C.ASSERT_NOT):
            continue
        if op is C.SUBPATTERN:
            return border(av[3], ignore or bool(av[1] & IGNORE), last)
        if op is C.BRANCH:
            found = [border(x, ignore, last) for x in av[1]]
            if not all(found) or len({kind for _, kind in found if kind}) > 1:
                return None
            return set().union(*(chars for chars, _ in found)), max(kind for _, kind in found)
        if op in (C.MAX_REPEAT, C.MIN_REPEAT) and av[0] > 0:
            return border(av[2], ignore, last)
        return place(op, av, ignore)
    return None


def stretches(steps: list[Step]) -> list[set[str]]:
    """What places side by side offer: one, two or three of them, or two around one that can be missing."""
    out = []
    for i, (chars, _, missing) in enumerate(steps):
        for size in (1, 2, 3):
            part = steps[i:i + size]
            if missing or len(part) < size or part[-1][2] or len({kind for _, kind, _ in part if kind}) > 1:
                continue
            ways = [[c for c, _, _ in part]]
            if size == 3 and part[1][2]:
                ways.append([chars, part[2][0]])
            elif size == 2 and part[1][2]:
                continue
            if sum(math.prod(map(len, way)) for way in ways) <= MOST:
                out.append({"".join(x) for way in ways for x in itertools.product(*way)})
    return out


def shapes(items, ignore: bool, steps: list[Step]) -> tuple[list[Step], list[set[str]]]:
    """Sets of stretches; every match of the items has one of each set. ``steps``: the places right before them, and
    in the result those at their end, to go on with."""
    out: list[set[str]] = []

    def stop(after: tuple[set[str], int] | None = None) -> None:
        """What follows is not right beside these places, but beside ``after``."""
        nonlocal steps
        out.extend(stretches(steps))
        steps = [(*after, False)] if after else []

    for op, av in items:
        if found := place(op, av, ignore):
            steps = [*steps, (*found, False)]
        elif op in (C.AT, C.ASSERT_NOT):
            pass  # no character of its own
        elif op is C.ASSERT:  # what it sees is right behind these places, and so is what follows
            rest, more = shapes(av[1], ignore, steps if av[0] > 0 else [])
            out += more + stretches(rest)
        elif op is C.SUBPATTERN:
            steps, more = shapes(av[3], ignore or bool(av[1] & IGNORE), steps)
            out += more
        elif op in (C.MAX_REPEAT, C.MIN_REPEAT):
            low, high, item = av
            single = place(*item[0], ignore) if len(item) == 1 else None
            if single and (low, high) == (0, 1):
                steps = [*steps, (*single, True)]
            elif single and low:
                steps = [*steps, *[(*single, False)] * min(low, 3)]
                if high > min(low, 3):
                    stop()
                    steps = [(*single, False)] * min(low, 3)
            elif low:
                if first := border(item, ignore, False):
                    steps = [*steps, (*first, False)]
                stop(border(item, ignore, True))
                rest, more = shapes(item, ignore, [])
                out += more + stretches(rest)
            else:
                stop()
        elif op is C.BRANCH:
            if first := border([(op, av)], ignore, False):
                steps = [*steps, (*first, False)]
            stop(border([(op, av)], ignore, True))
            branches = [more + stretches(rest) for rest, more in (shapes(x, ignore, []) for x in av[1])]
            if all(branches):  # the longest stretches of each branch, or the fewest
                for order in (lambda found: (-min(map(len, found)), len(found)), len):
                    out.append(set().union(*(min(found, key=order) for found in branches)))
        else:
            stop()
    return steps, out


def best_shapes(pattern: str, flags: int, texts: list[set[str]]) -> str:
    """The set that the fewest of these texts have, "" if there is none. ``texts``: the stretches of each one."""
    rest, found = shapes(P.parse(pattern, flags), bool(flags & IGNORE), [])
    sets = [x for x in found + stretches(rest) if len(x) <= MOST and "|" not in "".join(x)]
    best = min(sets, key=lambda x: (sum(not x.isdisjoint(t) for t in texts), sum(map(len, x)), sorted(x)), default=())
    return "|".join(sorted(best))


def look(text: str) -> set[str]:
    """All stretches of a text, as python.js sees them."""
    forms = ["".join(map(shape_of, form)) for form in (text, text.lower())]
    return {form[i:i + n] for form in forms for n in (1, 2, 3) for i in range(len(form) - n + 1)}


# -- the module ------------------------------------------------------------------------------------

METHODS = {"lower": "toLowerCase", "upper": "toUpperCase", "startswith": "startsWith", "endswith": "endsWith"}
HELPERS = ("split", "rstrip", "strip", "lstrip", "isascii", "islower", "isupper", "isdigit", "isalpha", "isalnum",
           "removeprefix", "removesuffix", "count", "find", "zfill")
HOLE = "qxz{}zxq"  # stands for a variable inside a pattern
# What python.js does in its own way, because there the time goes: compiling patterns and trying the rules.
RUNTIME = ("_apply", "_compiled")


def quote(s: str) -> str:
    return json.dumps(s, ensure_ascii=False)


LISTS = (ast.List, ast.ListComp, ast.Tuple)


class Translator:
    def __init__(self, module, source: str):
        self.module, self.tree = module, ast.parse(source)
        self.lists: set[str] = set()  # the variables of the present function that hold a list

    def fail(self, node, why: str):
        raise SystemExit(f"{self.module.__file__}:{getattr(node, 'lineno', '?')}: cannot be translated: {why}\n  "
                         f"{ast.unparse(node)[:200]}\nTeach js/tools how to say this in JavaScript.")

    # -- patterns ----------------------------------------------------------------------------------
    def literal(self, source: str, flags: int = 0) -> str:
        """A pattern as an expression: r("...", "gi"); the text module puts the letters of \\w in."""
        out, f = regex(source, flags)
        return f"r({quote(out)}{', ' + quote(f) if f != 'g' else ''})"

    def constant(self, node):
        """The value of an expression made of constants of the module, else None."""
        try:
            return eval(compile(ast.Expression(node), "", "eval"), {**vars(self.module), "__builtins__": {}})
        except (AttributeError, IndexError, KeyError, NameError, SyntaxError, TypeError, ValueError):
            return None

    def pattern(self, node, flags=None) -> str:
        f = 0
        if flags is not None:
            f = int(eval(compile(ast.Expression(flags), "", "eval"), {"re": re}))
        value = self.constant(node)
        if isinstance(value, re.Pattern):
            return self.literal(value.pattern, value.flags)
        if isinstance(value, str):
            return self.literal(value, f)
        if isinstance(node, ast.JoinedStr):  # rf"\b{spelled}\b" with a variable of letters
            text, names = "", []
            for part in node.values:
                if isinstance(part, ast.Constant):
                    text += part.value
                elif isinstance(v := self.constant(part.value), str):
                    text += v
                else:
                    text += HOLE.format("abcdefgh"[len(names)])
                    names.append(self.expr(part.value))
            out, g = regex(text, f)
            out = quote(out)
            for k, name in enumerate(names):
                out = out.replace(HOLE.format("abcdefgh"[k]), f'" + {name} + "')
            return f"r({out}{', ' + quote(g) if g != 'g' else ''})"
        if isinstance(node, ast.Name):
            return node.id
        self.fail(node, "a pattern that is not constant")

    def replacement(self, node) -> str:
        value = self.constant(node)
        if isinstance(value, str):
            return quote(template(value))
        if isinstance(node, ast.JoinedStr):
            parts = []
            for p in node.values:
                v = p.value if isinstance(p, ast.Constant) else self.constant(p.value)
                parts.append(quote(template(v)) if isinstance(v, str) else self.expr(p.value))
            return " + ".join(parts)
        return self.expr(node)

    # -- expressions -------------------------------------------------------------------------------
    def is_list(self, node) -> bool:
        if isinstance(node, ast.Name):
            return node.id in self.lists or isinstance(getattr(self.module, node.id, None), (list, tuple))
        if isinstance(node, ast.Call):
            name = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", "")
            return name in ("findall", "split", "groups", "sorted", "list", "zip", "enumerate")
        return isinstance(node, LISTS) or isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Slice) and self.is_list(node.value)

    def test(self, node) -> str:
        """An expression of which only the truth counts: an empty list is true in JavaScript."""
        if isinstance(node, ast.BoolOp):
            sign = " && " if isinstance(node.op, ast.And) else " || "
            return sign.join(f"({self.test(v)})" if isinstance(v, (ast.BoolOp, ast.IfExp)) else self.test(v) for v in node.values)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            x = self.test(node.operand)
            return f"!({x})" if isinstance(node.operand, (ast.BinOp, ast.IfExp, ast.BoolOp, ast.Compare)) else f"!{x}"
        return f"{self.side(node)}.length" if self.is_list(node) else self.expr(node)

    def expr(self, node) -> str:
        name = "e_" + type(node).__name__
        if not hasattr(self, name):
            self.fail(node, type(node).__name__)
        return getattr(self, name)(node)

    def side(self, node) -> str:
        s = self.expr(node)
        return f"({s})" if isinstance(node, (ast.BinOp, ast.IfExp, ast.BoolOp, ast.Compare, ast.Lambda)) else s

    def e_Constant(self, n):
        if n.value is None or isinstance(n.value, bool):
            return {None: "null", True: "true", False: "false"}[n.value]
        return quote(n.value) if isinstance(n.value, str) else repr(n.value)

    def e_Name(self, n):
        return n.id

    def e_JoinedStr(self, n):
        out = ""
        for p in n.values:
            if isinstance(p, ast.Constant):
                out += re.sub(r"[`\\]|\$(?=\{)", r"\\\g<0>", p.value).replace("\n", "\\n")
            elif p.format_spec or p.conversion != -1:
                self.fail(n, "a format")
            else:
                out += "${" + self.expr(p.value) + "}"
        return f"`{out}`"

    def e_BinOp(self, n):
        op = type(n.op).__name__
        if op == "Mult" and isinstance(n.left, ast.List) and len(n.left.elts) == 1:
            return f"Array({self.expr(n.right)}).fill({self.expr(n.left.elts[0])})"
        if op == "Mult" and isinstance(n.left, ast.Constant) and isinstance(n.left.value, str):
            return f"{quote(n.left.value)}.repeat(Number({self.expr(n.right)}))"
        if op == "Mod" and isinstance(n.left, (ast.Constant, ast.JoinedStr)):
            self.fail(n, "a string format")
        if self.is_list(n.left) or self.is_list(n.right):
            self.fail(n, "to calculate with lists; write [*a, *b]")
        a, b = self.side(n.left), self.side(n.right)
        if op == "FloorDiv":
            return f"Math.floor({a} / {b})"
        sign = {"Add": "+", "Sub": "-", "Mult": "*", "Mod": "%", "Div": "/"}.get(op) or self.fail(n, op)
        if op == "Add" and isinstance(n.left, ast.BinOp) and isinstance(n.left.op, ast.Add):
            a = self.expr(n.left)
        return f"{a} {sign} {b}"

    def e_UnaryOp(self, n):
        return "-" + self.side(n.operand) if isinstance(n.op, ast.USub) else self.test(n)

    def e_BoolOp(self, n):
        if any(self.is_list(v) for v in n.values):
            self.fail(n, "a list with and, or")
        sign = " && " if isinstance(n.op, ast.And) else " || "
        return sign.join(f"({self.expr(v)})" if isinstance(v, (ast.BoolOp, ast.IfExp)) or isinstance(v, ast.Compare) and len(v.ops) > 1
                         else self.expr(v) for v in n.values)

    def e_IfExp(self, n):
        body = f"({self.expr(n.body)})" if isinstance(n.body, ast.IfExp) else self.expr(n.body)
        test = self.test(n.test)
        return f"{f'({test})' if isinstance(n.test, ast.IfExp) else test} ? {body} : {self.expr(n.orelse)}"

    def e_Compare(self, n):
        out, left = [], n.left
        for op, right in zip(n.ops, n.comparators):
            a, b, kind = self.side(left), self.side(right), type(op).__name__
            if kind in ("In", "NotIn"):
                out.append(("!" if kind == "NotIn" else "") + f"has({b}, {a})")
            elif self.is_list(left) or self.is_list(right):
                self.fail(n, "to compare lists")
            elif kind in ("Is", "IsNot"):
                if b != "null":
                    self.fail(n, "is, except for None")
                out.append(f"{a} {'==' if kind == 'Is' else '!='} null")  # a group without a match is undefined
            else:
                sign = {"Eq": "===", "NotEq": "!==", "Lt": "<", "LtE": "<=", "Gt": ">", "GtE": ">="}[kind]
                out.append(f"{a} {sign} {b}")
            left = right
        return " && ".join(out)

    def e_Tuple(self, n):
        return "[" + ", ".join(self.expr(e) for e in n.elts) + "]"

    e_List = e_Tuple

    def e_Set(self, n):
        return "new Set(" + self.e_Tuple(n) + ")"

    def e_Starred(self, n):
        return "..." + self.expr(n.value)

    def e_Dict(self, n):
        return "({ " + ", ".join(f"{key(k.value)}: {self.expr(v)}" for k, v in zip(n.keys, n.values)) + " })"

    def e_Subscript(self, n):
        x, s = self.side(n.value), n.slice
        if isinstance(s, ast.Slice):
            if s.step:
                self.fail(n, "a slice with steps")
            low, high = self.expr(s.lower) if s.lower else "0", self.expr(s.upper) if s.upper else ""
            return f"{x}.slice({low}{', ' + high if high else ''})"
        if isinstance(s, ast.Constant) and isinstance(s.value, str) and isinstance(n.value, ast.Name) and n.value.id in ("m", "d"):
            return f"{x}.groups.{s.value}"
        if isinstance(s, ast.UnaryOp):
            return f"{x}.at({self.expr(s)})"
        return f"{x}[{self.expr(s)}]"

    def e_Lambda(self, n):
        return f"({', '.join(a.arg for a in n.args.args)}) => {self.expr(n.body)}"

    def target(self, t):
        return t.id if isinstance(t, ast.Name) else "[" + ", ".join(self.target(e) for e in t.elts) + "]"

    def e_ListComp(self, n):
        if len(n.generators) != 1:
            self.fail(n, "two loops in one list")
        g = n.generators[0]
        out, t = f"[...{self.side(g.iter)}]", self.target(g.target)
        for test in g.ifs:
            out += f".filter(({t}) => {self.test(test)})"
        return out if self.expr(n.elt) == t else f"{out}.map(({t}) => {self.expr(n.elt)})"

    e_GeneratorExp = e_ListComp

    def e_SetComp(self, n):
        return f"new Set({self.e_ListComp(n)})"

    def e_Attribute(self, n):
        return f"{self.expr(n.value)}.input" if n.attr == "string" else self.fail(n, f"the attribute {n.attr}")

    def e_Call(self, n):
        f, args = n.func, n.args
        if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) and f.value.id == "re":
            return self.re_call(n, f.attr, args)
        names = {k.arg: ast.unparse(k.value) for k in n.keywords}
        if isinstance(f, ast.Name) and f.id == "sorted" and names == {"key": "len", "reverse": "True"}:
            return f"[...{self.expr(args[0])}].sort((a, b) => b.length - a.length)"
        if names:
            self.fail(n, "a call with names")
        if isinstance(f, ast.Name):
            a, kind = [self.expr(x) for x in args], f.id
            simple = {"str": "String({})", "int": "parseInt({}, 10)", "bool": "Boolean({})", "list": "[...{}]",
                      "set": "new Set({})", "sorted": "[...{}].sort()", "abs": "Math.abs({})"}
            if kind == "len":
                return f"{self.side(args[0])}.length"
            if kind in ("any", "all") and not isinstance(args[0], (ast.GeneratorExp, ast.ListComp, ast.Name)):
                self.fail(n, f"{kind} of this")
            if kind in simple and len(a) == 1:
                return simple[kind].format(a[0])
            if kind in ("min", "max"):
                return f"Math.{kind}({', '.join(a) if len(a) > 1 else '...' + a[0]})"
            if kind in ("sum", "any", "all", "zip", "enumerate") or callable(getattr(self.module, kind, None)):
                return f"{kind}({', '.join(a)})"
            self.fail(n, f"the function {kind}")
        if not isinstance(f, ast.Attribute):
            self.fail(n, "this call")
        x, kind = self.side(f.value), f.attr
        if kind == "sub" and len(args) == 2:
            return f"sub({x}, {self.replacement(args[0])}, {self.expr(args[1])})"
        a = [self.expr(v) for v in args]
        if kind in ("search", "match", "fullmatch", "findall") and len(a) == 1:
            return f"{kind}({x}, {a[0]})"
        if kind == "split" and len(a) > 1 or kind == "get" and self.is_list(f.value):
            self.fail(n, f"{kind} with these arguments")
        if kind in METHODS and len(a) <= 1:
            return f"{x}.{METHODS[kind]}({', '.join(a)})"
        if kind in HELPERS:
            return f"{kind}({', '.join([x, *a])})"
        known = {"replace": "{x}.replaceAll({a})", "join": "[...{a}].join({x})", "get": "get({x}, {a})", "groups": "{x}.slice(1)",
                 "start": "{x}.index", "end": "({x}.index + {x}[0].length)", "append": "{x}.push({a})", "add": "{x}.add({a})",
                 "index": "{x}.indexOf({a})", "isdisjoint": "isdisjoint({x}, {a})"}
        if kind not in known or (kind in ("groups", "start", "end") and a):
            self.fail(n, f"the method {kind}")
        return known[kind].format(x=x, a=", ".join(a))

    def re_call(self, n, kind, args):
        flags = next((k.value for k in n.keywords if k.arg == "flags"), None)
        if kind == "compile":
            return self.pattern(args[0], args[1] if len(args) > 1 else flags)
        if kind == "sub" and len(args) == 3:
            return f"sub({self.pattern(args[0], flags)}, {self.replacement(args[1])}, {self.expr(args[2])})"
        if kind in ("search", "match", "fullmatch", "findall", "split"):
            return f"{'splitAt' if kind == 'split' else kind}({self.pattern(args[0], args[2] if len(args) > 2 else flags)}, {self.expr(args[1])})"
        self.fail(n, f"re.{kind}")

    # -- statements --------------------------------------------------------------------------------
    def body(self, nodes, pad: str, known: set[str]) -> str:
        """``known``: the names that have been declared. A name lives in the whole function, as in Python."""
        out = ""
        for n in nodes:
            if isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant):
                continue  # the docstring
            if isinstance(n, ast.Return):
                out += f"{pad}return {self.expr(n.value) if n.value else 'null'};\n"
            elif isinstance(n, ast.Assign) and len(n.targets) == 1:
                names = assigned([n])
                self.lists = self.lists | names if self.is_list(n.value) and isinstance(n.targets[0], ast.Name) else self.lists - names
                if names & known and names - known:
                    self.fail(n, "new and old names in one assignment")
                left = self.target(n.targets[0]) if names else self.expr(n.targets[0])
                out += f"{pad}{'let ' if names - known else ''}{left} = {self.expr(n.value)};\n"
                known |= names
            elif isinstance(n, ast.AugAssign) and isinstance(n.op, ast.Add) and not self.is_list(n.target) and not self.is_list(n.value):
                out += f"{pad}{self.expr(n.target)} += {self.expr(n.value)};\n"
            elif isinstance(n, ast.If):
                out += f"{pad}if ({self.test(n.test)}) {{\n{self.body(n.body, pad + '  ', known)}{pad}}}"
                while len(n.orelse) == 1 and isinstance(n.orelse[0], ast.If):
                    n = n.orelse[0]
                    out += f" else if ({self.test(n.test)}) {{\n{self.body(n.body, pad + '  ', known)}{pad}}}"
                out += f" else {{\n{self.body(n.orelse, pad + '  ', known)}{pad}}}\n" if n.orelse else "\n"
            elif isinstance(n, ast.For) and not n.orelse:
                out += f"{pad}for (let {self.target(n.target)} of {self.expr(n.iter)}) {{\n{self.body(n.body, pad + '  ', known)}{pad}}}\n"
            elif isinstance(n, ast.Expr):
                out += f"{pad}{self.expr(n.value)};\n"
            else:
                self.fail(n, type(n).__name__)
        return out

    def function(self, n: ast.FunctionDef) -> str:
        args = [a.arg for a in n.args.args]
        if n.args.defaults or n.args.kwonlyargs or n.args.vararg or n.args.kwarg:
            self.fail(n, "arguments with values")
        self.lists = set()
        first, inner = set(args), set()  # what is set first inside an if or a loop has to be declared before it
        for x in n.body:
            inner |= (assigned([x]) - first) if isinstance(x, (ast.If, ast.For)) else set()
            first |= assigned([x])
        for loop in (x for x in ast.walk(n) if isinstance(x, ast.For)):
            names, inside = {x.id for x in ast.walk(loop.target) if isinstance(x, ast.Name)}, {id(x) for x in ast.walk(loop)}
            if any(isinstance(x, ast.Name) and x.id in names and id(x) not in inside and not self.local(n, x) for x in ast.walk(n)):
                self.fail(loop, "the variable of a loop that is used elsewhere")
        out = f"  let {', '.join(sorted(inner))};\n" if inner else ""
        return f"function {n.name}({', '.join(args)}) {{\n{out}{self.body(n.body, '  ', set(args) | inner)}}}\n"

    @staticmethod
    def local(function, name) -> bool:
        """Whether a name belongs to another loop, a comprehension or a lambda of its own."""
        for x in ast.walk(function):
            if isinstance(x, (ast.For, ast.ListComp, ast.GeneratorExp, ast.SetComp, ast.Lambda)) and any(y is name for y in ast.walk(x)):
                targets = [x.target] if isinstance(x, ast.For) else [a for a in x.args.args] if isinstance(x, ast.Lambda) else [g.target for g in x.generators]
                if name.id in {getattr(y, "id", getattr(y, "arg", None)) for t in targets for y in ast.walk(t)}:
                    return True
        return False

    def value(self, name: str) -> str:
        v = getattr(self.module, name)
        if isinstance(v, re.Pattern):
            return self.literal(v.pattern, v.flags)
        try:
            return plain(v)
        except TypeError as e:
            raise SystemExit(f"{self.module.__file__}: {name} cannot be translated: {e}") from None


def assigned(nodes) -> set[str]:
    """The names that these statements set, without the variables of loops."""
    out = set()
    for n in nodes:
        if isinstance(n, ast.Assign):
            for t in n.targets:
                out |= {e.id for e in (t.elts if isinstance(t, ast.Tuple) else [t]) if isinstance(e, ast.Name)}
        elif isinstance(n, (ast.If, ast.For)):
            out |= assigned(n.body) | assigned(n.orelse)
    return out


def plain(v) -> str:
    """A constant: numbers, strings, and lists, sets and tables of them."""
    if isinstance(v, dict):
        return "{ " + ", ".join(f"{key(k)}: {plain(x)}" for k, x in v.items()) + " }"
    if isinstance(v, (set, frozenset)):
        return f"new Set([{', '.join(map(plain, sorted(v)))}])"
    if isinstance(v, (list, tuple)):
        return f"[{', '.join(map(plain, v))}]"
    if v is None or isinstance(v, (str, int, float)):
        return json.dumps(v, ensure_ascii=False)
    raise TypeError(f"a {type(v).__name__}")


def key(k) -> str:
    if not isinstance(k, (str, int)) or isinstance(k, bool):
        raise SystemExit(f"{k!r} as the key of a table cannot be translated")
    return k if isinstance(k, str) and re.fullmatch(r"[A-Za-z_]\w*", k, re.ASCII) else quote(str(k))


def template(s: str) -> str:
    """A replacement: "\\1 đến " -> "$1 đến "."""
    out = re.sub(r"\\(\d)", r"$\1", s)
    if "$" in s or "\\" in out:
        raise SystemExit(f"unknown replacement {s!r}")
    return out


def translate(module, source: str, texts: list[str]) -> str:
    """The body of rules.js: only what the public functions and the rules reach. ``texts`` are samples, see ``best_shapes``."""
    t = Translator(module, source)
    functions = {n.name: n for n in t.tree.body if isinstance(n, ast.FunctionDef)}
    names, rows = [], None
    for n in t.tree.body:
        if isinstance(n, (ast.Assign, ast.AnnAssign)):
            target = n.targets[0] if isinstance(n, ast.Assign) else n.target
            set_here = [x.id for x in ast.walk(target) if isinstance(x, ast.Name)]
            if set_here == ["_RULES"] and isinstance(n.value, ast.List):
                rows = n.value.elts
            names += [name for name in set_here if name != "_RULES"]
        elif not isinstance(n, (ast.FunctionDef, ast.Import, ast.ImportFrom, ast.Expr)):
            t.fail(n, type(n).__name__)
    if rows is None or len(rows) != len(module._RULES):
        raise SystemExit(f"{module.__file__}: _RULES is not a list of (need, pattern, flags, replacement) any more")
    seen = [(module._signs(text), look(text)) for text in texts]
    rules, needed = "", ["_signs", *(name for name in functions if not name.startswith("_"))]
    for row, (need, pattern, bits, replacement) in zip(rows, module._RULES):
        out, flags = regex(pattern, bits)
        t.lists = set()
        what = quote(template(replacement)) if isinstance(replacement, str) else t.expr(row.elts[3])
        tried = [stretch for signs, stretch in seen if all(not signs.isdisjoint(group) for group in need.split())]
        rules += f"  [{quote(need)}, {quote(out)}, {quote(flags)}, {what}, {quote(best_shapes(pattern, bits, tried))}],\n"
        needed += [x.id for x in ast.walk(row.elts[3]) if isinstance(x, ast.Name)]
    code, done = {}, set()
    while needed:
        name = needed.pop()
        if name in done or name not in functions or name in RUNTIME:
            continue
        done.add(name)
        code[name] = t.function(functions[name])
        needed += [x.id for x in ast.walk(functions[name]) if isinstance(x, ast.Name)]
    functions_js = "\n".join(code[name] for name in functions if name in code)
    used, constants = set(re.findall(r"\w+", functions_js + rules)), ""
    constants = "".join(f"const {name} = {t.value(name)};\n" for name in dict.fromkeys(names) if name in used)
    return f"{constants}\nconst RULES = [\n{rules}];\nconst _apply = (text) => apply(RULES, text, _signs);\n\n{functions_js}"


HEAD = """// Made by js/tools/build_text.py from textnorm_vi_rules.py. Change the rules there, not here.
import { HELPERS } from "./python.js";

"""


def module_text(module, source: str, texts: list[str] = ()) -> str:
    code = translate(module, source, texts)
    helpers = ("r", "sub", "search", "match", "fullmatch", "findall", "splitAt", "apply", "has", "get", "sum", "any", "all", "zip", "enumerate", "isdisjoint", *HELPERS)
    names = [n for n in helpers if re.search(rf"(?:(?<=\.\.\.)|(?<![\w.])){n}\(", code)]
    exported = [n.name for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and not n.name.startswith("_")]
    return HEAD.replace("HELPERS", ", ".join(names)) + code + f"\nexport {{ {', '.join(exported)} }};\n"
