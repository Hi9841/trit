"""Runs a compute shader without a GPU: it turns the WGSL into Python, one generator for each lane.

The lanes of a workgroup run one after the other up to the next barrier. All of them have to reach the same
one, and no lane may touch a place of the workgroup or storage memory that another lane wrote since the
barrier before. It knows the part of WGSL that the decoders use. Numbers are Python's: whole numbers must
stay in u32, and floats have 64 bits, so give it values that need no rounding.
"""

import math
import re
import struct

TOKEN = re.compile(r"\s+|//[^\n]*|(0x[0-9a-fA-F]+|\d+\.?\d*(?:e-?\d+)?)[uif]?|([A-Za-z_]\w*)|(\+=|>>|<<|<=|>=|==|!=|&&|\|\||->|.)", re.S)


def written_out(source):
    """The lines that end with `//for 0..4` or `//for 8 4 2`, once for each number: `written_out` of src/gpu/mod.rs."""
    out = []
    for line in source.splitlines():
        line, _, numbers = line.partition("//for ")
        if ".." in numbers:
            first, end = map(int, numbers.split(".."))
            numbers = range(first, end)
        elif numbers:
            numbers = numbers.split()
        out += [line.replace("$", str(number)) for number in numbers] if numbers else [line]
    return "\n".join(out)


def tokens(source):
    out = []
    for found in TOKEN.finditer(source):
        number, word, sign = found.groups()
        if number is not None:
            out.append(number)
        elif word or sign:
            out.append(word or sign)
    return out


class Vec(list):
    """A vector: every operation is one for each part."""

    def _with(self, other, act):
        other = other if isinstance(other, Vec) else (other,) * len(self)
        return Vec(act(a, b) for a, b in zip(self, other, strict=True))

    __add__ = __iadd__ = __radd__ = lambda a, b: a._with(b, lambda x, y: x + y)
    __mul__ = __rmul__ = lambda a, b: NotImplemented if b is DIVIDE else a._with(b, lambda x, y: x * y)
    __gt__ = lambda a, b: a._with(b, lambda x, y: x > y)
    __lt__ = lambda a, b: a._with(b, lambda x, y: x < y)
    __eq__ = lambda a, b: a._with(b, lambda x, y: x == y)
    __ne__ = lambda a, b: a._with(b, lambda x, y: x != y)
    __and__ = lambda a, b: a._with(b, lambda x, y: x & y)
    __or__ = lambda a, b: a._with(b, lambda x, y: x | y)
    __hash__ = None


class Divide:
    """`a / b` is written `a * DIVIDE * b`, which has the same precedence: whole numbers give a whole number."""

    def __init__(self, left=None):
        self.left = left

    def __rmul__(self, left):
        return Divide(left)

    def __mul__(self, right):
        if isinstance(self.left, Vec):
            return self.left._with(right, lambda x, y: x / y)
        return self.left // right if isinstance(self.left, int) else self.left / right


DIVIDE = Divide()


def fresh(value):
    """A vector in a variable or in memory is a copy."""
    return Vec(value) if isinstance(value, Vec) else value


def vector(size):
    def make(*parts):
        flat = [x for p in parts for x in (p if isinstance(p, Vec) else (p,))]
        return Vec(flat * size if len(flat) == 1 else flat)
    return make


def select(no, yes, which):
    if isinstance(which, Vec):
        return Vec(b if w else a for a, b, w in zip(no, yes, which, strict=True))
    return yes if which else no


def bits(value):
    if isinstance(value, Vec):
        return Vec(map(bits, value))
    if isinstance(value, float):
        return struct.unpack("<I", struct.pack("<f", value))[0]
    return value


def as_float(value):
    if isinstance(value, Vec):
        return Vec(map(as_float, value))
    return struct.unpack("<f", struct.pack("<I", value))[0]


def pack(pair):
    return struct.unpack("<I", struct.pack("<2e", *pair))[0]


def unpack(word):
    return Vec(struct.unpack("<2e", struct.pack("<I", word)))


def larger(a, b):
    return Vec(map(max, a, b)) if isinstance(a, Vec) else max(a, b)


class Memory:
    """An array that the lanes share, and who wrote each place since the last barrier."""

    def __init__(self, run, name, values):
        self.run, self.name, self.values, self.writer, self.reader = run, name, values, {}, {}

    def check(self, at, writes):
        if not 0 <= at < len(self.values):
            raise IndexError(f"{self.name}[{at}] of {len(self.values)}")
        epoch, lane = self.run.epoch, self.run.lane
        for seen in (self.writer, self.reader) if writes else (self.writer,):
            when, who = seen.get(at, (-1, lane))
            if when == epoch and who != lane:
                raise RuntimeError(f"{self.name}[{at}]: lanes {who} and {lane} race")

    def __getitem__(self, at):
        self.check(at, False)
        self.reader[at] = (self.run.epoch, self.run.lane)
        return self.values[at]

    def __setitem__(self, at, value):
        self.check(at, True)
        if isinstance(value, int) and not 0 <= value < 2**32:
            raise OverflowError(f"{self.name}[{at}] = {value}")
        self.writer[at] = (self.run.epoch, self.run.lane)
        self.values[at] = fresh(value)


class Shader:
    def __init__(self, source):
        source = written_out(source)
        self.t, self.at = tokens(source), 0
        self.shared, self.locals, self.lines, self.waits = {}, set(), [], set()
        # A function with a barrier is a generator, and so is one that calls it.
        for found in re.finditer(r"\bfn (\w+)[^{]*\{([^\n]*\}|.*?\n\})", re.sub(r"//[^\n]*", "", source), re.S):
            if re.search(r"workgroupBarrier|workgroupUniformLoad", found[2]):
                self.waits.add(found[1])
        while self.at < len(self.t):
            self.item()

    # Tokens.
    def peek(self):
        return self.t[self.at]

    def take(self, want=None):
        token = self.t[self.at]
        if want is not None and token != want:
            raise SyntaxError(f"{want} expected, found {' '.join(self.t[self.at:self.at + 8])}")
        self.at += 1
        return token

    def skip(self, open_, close):
        """Skips brackets and what is in them."""
        depth = 0
        while True:
            token = self.take()
            depth += (token == open_) - (token.count(close) if close == ">" else token == close)
            if depth == 0:
                return

    def type(self):
        name, start = self.take(), self.at
        if self.peek() == "<":
            self.skip("<", ">")
        return name + "".join(self.t[start:self.at])

    # Declarations.
    def item(self):
        while self.peek() == "@":
            self.take()
            self.take()
            if self.peek() == "(":
                start = self.at
                self.skip("(", ")")
                self.attribute = "".join(self.t[start + 1:self.at - 1])
        kind = self.take()
        if kind == "struct":
            self.take()
            self.skip("{", "}")
        elif kind == "const":
            name = self.take()
            self.take(":")
            self.type()
            self.take("=")
            self.lines.append(f"{name} = {self.expression(';')}")
        elif kind == "var":
            space = ""
            if self.peek() == "<":
                start = self.at
                self.skip("<", ">")
                space = self.t[start + 1]
            name = self.take()
            self.take(":")
            self.shared[name] = (space, self.type())
            self.take(";")
        elif kind == "fn":
            self.function()
        elif kind != ";":
            raise SyntaxError(kind)

    def function(self):
        name, builtins, given = self.take(), {}, []
        size = getattr(self, "attribute", "1")
        self.take("(")
        while self.peek() != ")":
            built = None
            if self.peek() == "@":
                self.at += 3
                built = self.take()
                self.take(")")
            given.append(self.take())
            builtins[given[-1]] = built
            self.take(":")
            self.type()
            if self.peek() == ",":
                self.take()
        self.take(")")
        if self.peek() == "->":
            self.take()
            self.type()
        # A parameter or a variable can have the name of a buffer.
        self.locals = set(given)
        self.lines.append(f"def {name}({', '.join(given)}):")
        self.block(1)
        if name in self.waits or any(builtins.values()):
            self.lines += ["    return", "    yield"]
        self.entry = (name, builtins, size)

    # Statements.
    def block(self, depth):
        self.take("{")
        self.put(depth, "pass")
        while self.peek() != "}":
            self.statement(depth)
        self.take("}")

    def put(self, depth, line):
        self.lines.append("    " * depth + line)

    def condition(self):
        self.take("(")
        return self.expression(")")

    def statement(self, depth, update=None):
        token = self.peek()
        if token in ("let", "var"):
            self.assignment(depth, ";")
        elif token == "if":
            self.take()
            self.put(depth, f"if {self.condition()}:")
            self.block(depth + 1)
            if self.peek() == "else":
                self.take()
                self.put(depth, "else:")
                if self.peek() == "if":
                    self.statement(depth + 1)
                else:
                    self.block(depth + 1)
        elif token == "while":
            self.take()
            self.put(depth, f"while {self.condition()}:")
            self.block(depth + 1)
        elif token == "for":
            self.take()
            self.take("(")
            self.assignment(depth, ";")
            test, start = self.expression(";"), len(self.lines)
            self.assignment(0, ")")
            step = self.lines.pop()
            assert len(self.lines) == start
            self.put(depth, f"while {test}:")
            self.updates = getattr(self, "updates", []) + [step]
            self.block(depth + 1)
            self.put(depth + 1, self.updates.pop())
        elif token == "continue":
            self.take()
            self.take(";")
            self.put(depth, self.updates[-1])
            self.put(depth, "continue")
        elif token == "return":
            self.take()
            self.put(depth, f"return {self.expression(';')}")
        elif token == "workgroupBarrier":
            self.at += 3
            self.take(";")
            self.put(depth, "yield")
        elif token == "{":
            self.block(depth)
        else:
            self.assignment(depth, ";")

    def assignment(self, depth, end):
        """`let x: T = e`, `x = e`, `x[i] = e`, or a call."""
        if self.peek() in ("let", "var"):
            self.take()
            self.locals.add(self.peek())
        name = self.expression(end, stop=("=", "+=", ":"))
        if self.t[self.at - 1] == ":":
            self.type()
            if self.take() != "=":
                return
        if self.t[self.at - 1] in ("=", "+="):
            name += f" {self.t[self.at - 1]} fresh({self.expression(end)})"
        self.put(depth, name)

    # Expressions: Python has the same, but for some names.
    def expression(self, end, stop=()):
        out, depth = [], 0
        while True:
            token = self.take()
            if depth == 0 and (token == end or token in stop):
                return " ".join(out)
            depth += (token in "([") - (token in ")]")
            if token == "&&":
                token = "and"
            elif token == "||":
                token = "or"
            elif token == "/":
                token = "* DIVIDE *"
            elif token == "!":
                token = "not"
            elif token == "." and self.peek() in ("x", "y", "z", "w"):
                token = f"[{'xyzw'.index(self.take())}]"
            elif token == "." and self.peek() in ("xy", "zw"):
                token = "[0:2]" if self.take() == "xy" else "[2:4]"
            elif token == ".":
                token = "." + self.take()
            elif token in ("array", "bitcast") or re.fullmatch(r"vec\d", token):
                start = self.at
                self.skip("<", ">")
                if token == "bitcast":
                    token = "as_float" if "f32" in self.t[start:self.at] else "bits"
                elif token == "array":
                    token = "array"
            elif token == "workgroupUniformLoad":
                self.take("(")
                self.take("&")
                token = f"(yield from load('{self.take()}'))"
                self.take(")")
            elif token in self.waits:
                token = f"yield from {token}"
            elif token in self.shared and token not in self.locals:
                token = f"G.{token}"
            out.append(token)

    def run(self, workgroups, **bound):
        """Runs the last function for `workgroups` groups, one number or the two of a dispatch; `bound` has the buffers, as lists, and the uniforms, as dicts."""
        name, builtins, size = self.entry
        size = [int(part) for part in size.split(",") if part] + [1, 1]

        class State:
            epoch = lane = 0

        class Fields:
            def __init__(self, fields):
                self.__dict__.update(fields)

        G = State()
        for key, value in bound.items():
            setattr(G, key, Fields(value) if isinstance(value, dict) else Memory(G, key, value))

        def load(key):
            yield
            value = getattr(G, key)
            yield
            return value

        known = dict(DIVIDE=DIVIDE, G=G, fresh=fresh, load=load, vec2=vector(2), vec3=vector(3), vec4=vector(4), select=select, bits=bits, as_float=as_float, array=lambda *v: list(v),
                     min=min, max=larger, exp=math.exp, tanh=math.tanh, fma=lambda a, b, c: a * b + c, pack2x16float=pack, unpack2x16float=unpack, true=True, false=False,
                     dot=lambda a, b: sum(x * y for x, y in zip(a, b)), i32=int, u32=int, clamp=lambda v, low, high: min(max(v, low), high))
        exec("\n".join(self.lines), known)
        lanes = [(x, y, z) for z in range(size[2]) for y in range(size[1]) for x in range(size[0])]
        across, down = workgroups if isinstance(workgroups, tuple) else (workgroups, 1)
        for group in ((x, y, 0) for y in range(down) for x in range(across)):
            for key, (space, kind) in self.shared.items():
                if space == "workgroup":
                    count = re.fullmatch(r"array<(.*),(\d+)>", kind)
                    setattr(G, key, Memory(G, key, [None] * int(count[2])) if count else None)
            values = lambda index, lane: {"workgroup_id": group, "local_invocation_id": lane, "local_invocation_index": index}
            running = [known[name](*(values(i, lane)[built] for built in builtins.values())) for i, lane in enumerate(lanes)]
            ended = 0
            while not ended:
                G.epoch += 1
                for G.lane, lane in enumerate(running):
                    ended += next(lane, "end") == "end"
                if ended not in (0, len(running)):
                    raise RuntimeError(f"{ended} of {len(running)} lanes ended before a barrier of the others")
