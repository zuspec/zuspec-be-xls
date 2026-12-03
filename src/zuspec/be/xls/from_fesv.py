"""The SV front end's run() as this backend's input shape.

fw-hdl-fe-sv describes a component's task code differently from what
``lower_proc`` reads. This module rewrites a copy of such a component:

- API endpoints ``fw_get_if``/``fw_put_if`` become port fields typed
  ``DataTypeGetIF``/``DataTypePutIF``;
- the TASK ``ProcBlock`` body becomes the ``run`` Function (a STEP block, a
  per-cycle ``run`` with ``metadata["fw_step"]``); ``proc_funcs`` become
  functions;
- ``await p.get(x)`` becomes ``x = await p.get()``; a hierarchical port
  reference becomes a field reference; a call by local name, a call by
  unresolved name;
- ``for (i = a; i < b; i += c)`` (``StmtFor`` over ``range``) becomes a
  ``StmtRepeat``;
- ``tick(this, n)`` is dropped: XLS schedules the activation itself, so the
  front end's cycle hints do not apply (the ports are ready/valid);
- packed structs become bit vectors of their total width, and a member
  ``s.f`` a part select (SV packs the first member into the MSBs).
"""
from __future__ import annotations

import copy
import dataclasses as dc
from typing import Dict, List, Optional, Sequence, Tuple

import zuspec.ir.core as ir

from .width import StaticSubsetError

_ENDPOINTS = {"fw_get_if": ir.DataTypeGetIF, "fw_put_if": ir.DataTypePutIF}


def wants_normalize(comp: ir.DataTypeComponent) -> bool:
    """True for a fe-sv component: task/step blocks and no ``run`` Function."""
    if any(isinstance(f, ir.Function) and f.name == "run"
           for f in list(comp.functions) + list(getattr(comp, "proc_processes", []) or [])):
        return False
    return any(b.kind in (ir.ProcKind.TASK, ir.ProcKind.STEP)
               for b in getattr(comp, "proc_blocks", []) or [])


class _Types:
    """Struct and typedef lookup by (possibly package-qualified) name."""

    def __init__(self, roots: Sequence[ir.Base], type_m: Optional[Dict[str, ir.Base]] = None):
        self.by_name: Dict[str, ir.DataType] = {}
        items = list((type_m or {}).items())
        items += [(getattr(r, "name", None), r) for r in roots]
        for k, v in items:
            if k and isinstance(v, ir.DataType) and k not in self.by_name:
                self.by_name[k] = v

    def resolve(self, t: Optional[ir.DataType], loc=None) -> Optional[ir.DataType]:
        seen = 0
        while isinstance(t, ir.DataTypeRef):
            n = t.ref_name
            m = self.by_name.get(n)
            if m is None:
                short = n.split("::")[-1]
                m = next((v for k, v in self.by_name.items()
                          if k.split("::")[-1] == short and v is not t), None)
            if m is None:
                raise StaticSubsetError(f"type {n!r} is not known", loc)
            t, seen = m, seen + 1
            if seen > 16:
                raise StaticSubsetError(f"type {n!r} refers to itself", loc)
        return t

    def width(self, t: ir.DataType, loc=None) -> int:
        t = self.resolve(t, loc)
        if isinstance(t, ir.DataTypeStruct):
            return sum(self.width(f.datatype, loc) for f in t.fields)
        if isinstance(t, ir.DataTypeInt):
            return t.bits
        if isinstance(t, ir.DataTypeEnum):
            from .width import from_ir
            return from_ir(t, loc).width
        raise StaticSubsetError(f"type {type(t).__name__} in a packed struct is not supported", loc)

    def flat(self, t: Optional[ir.DataType], loc=None) -> Optional[ir.DataType]:
        """*t* with structs as bit vectors; ints, enums and arrays unchanged."""
        if t is None:
            return None
        r = self.resolve(t, loc)
        if isinstance(r, ir.DataTypeStruct):
            return ir.DataTypeInt(bits=self.width(r, loc), signed=False)
        if isinstance(r, ir.DataTypeArray) and getattr(r, "element_type", None) is not None:
            r = copy.copy(r)
            r.element_type = self.flat(r.element_type, loc)
        return r

    def member(self, t: ir.DataType, name: str, loc=None) -> Tuple[int, int, ir.DataType]:
        """(lsb, width, type) of member *name* of the packed struct *t*."""
        st = self.resolve(t, loc)
        hi = self.width(st, loc)
        for f in st.fields:
            w = self.width(f.datatype, loc)
            if f.name == name:
                return hi - w, w, f.datatype
            hi -= w
        raise StaticSubsetError(f"struct {st.name!r} has no member {name!r}", loc)


def _const(v: int) -> ir.ExprConstant:
    return ir.ExprConstant(value=v)


class _Rewriter:
    """Rewrites one body (run or a function); *vars* gives the declared types."""

    def __init__(self, types: _Types, ports: Dict[str, int], funcs: set,
                 vars: Dict[Tuple[str, str], ir.DataType],
                 consts: Optional[Dict[str, ir.Expr]] = None,
                 field_m: Optional[Dict[int, ir.Expr]] = None):
        self.types = types
        self.field_m = field_m or {}
        self.consts = consts or {}
        self.ports = ports
        self.funcs = funcs
        self.vars = dict(vars)
        self._n = 0

    # -- the struct type of an expression, when it has one -------------------
    def struct_of(self, e: ir.Expr) -> Optional[ir.DataType]:
        t = None
        if isinstance(e, ir.ExprRefLocal):
            t = self.vars.get(("local", e.name)) or self.vars.get(("param", e.name))
        elif isinstance(e, ir.ExprRefParam):
            t = self.vars.get(("param", e.name))
        elif isinstance(e, ir.ExprAttribute):
            st = self.struct_of(e.value)
            if st is not None:
                t = self.types.member(st, e.attr, e.loc)[2]
        if t is None:
            return None
        r = self.types.resolve(t, getattr(e, "loc", None))
        return r if isinstance(r, ir.DataTypeStruct) else None

    # -- expressions ---------------------------------------------------------
    def expr(self, e):
        if isinstance(e, (ir.ExprRefLocal, ir.ExprRefParam)) and e.name in self.consts \
                and ("local", e.name) not in self.vars and ("param", e.name) not in self.vars:
            return self.consts[e.name]
        if isinstance(e, ir.ExprRefLocal) and ("param", e.name) in self.vars \
                and ("local", e.name) not in self.vars:
            # fe-sv names a function argument as a local
            return ir.ExprRefParam(name=e.name)
        if isinstance(e, ir.ExprRefField) and isinstance(e.base, ir.TypeExprRefSelf) \
                and e.index in self.field_m:
            return copy.copy(self.field_m[e.index])
        if isinstance(e, ir.ExprHierarchical) and len(e.elements) == 1 \
                and e.elements[0].name in self.ports:
            r = self.ports[e.elements[0].name]
            return copy.copy(r) if isinstance(r, ir.Expr) else \
                ir.ExprRefField(base=ir.TypeExprRefSelf(), index=r)
        if isinstance(e, ir.ExprAttribute) and e.attr not in ("get", "put", "try_get"):
            st = self.struct_of(e.value)
            if st is not None:
                lo, w, _ = self.types.member(st, e.attr, e.loc)
                return ir.ExprPartSelect(value=self.expr(e.value), base=_const(lo), width=w)
        if isinstance(e, ir.ExprCall) and isinstance(e.func, ir.ExprRefLocal) \
                and e.func.name in self.funcs:
            return ir.ExprCall(func=ir.ExprRefUnresolved(name=e.func.name),
                               args=[self.expr(a) for a in e.args])
        return self.generic(e)

    def generic(self, x):
        if not dc.is_dataclass(x) or not isinstance(x, ir.Base):
            return x
        kw = {}
        for f in dc.fields(x):
            if not f.init:
                continue
            v = getattr(x, f.name)
            if isinstance(v, list):
                v = [self.any(y) for y in v]
            elif isinstance(v, ir.Base):
                v = self.any(v)
            kw[f.name] = v
        return type(x)(**kw)

    def any(self, x):
        if isinstance(x, ir.Stmt):
            out = self.stmt(x)
            return out[0] if len(out) == 1 else ir.StmtPass()
        if isinstance(x, ir.Expr):
            return self.expr(x)
        if isinstance(x, ir.DataType):
            return self.types.flat(x)
        return self.generic(x)

    # -- statements ----------------------------------------------------------
    def stmts(self, body: Sequence[ir.Stmt]) -> List[ir.Stmt]:
        out: List[ir.Stmt] = []
        for s in body:
            out += self.stmt(s)
        return out

    def stmt(self, s: ir.Stmt) -> List[ir.Stmt]:
        for t in getattr(s, "targets", None) or [getattr(s, "target", None)]:
            if isinstance(t, ir.ExprRefField) and isinstance(self.field_m.get(t.index), ir.ExprRefLocal):
                raise StaticSubsetError("an input wire is written", s.loc)
        if isinstance(s, ir.StmtAnnAssign):
            key = var_of(s.target)
            if key is not None and s.ir_type is not None:
                self.vars[key] = s.ir_type
            return [ir.StmtAnnAssign(target=s.target, annotation=s.annotation,
                                     value=None if s.value is None else self.expr(s.value),
                                     ir_type=self.types.flat(s.ir_type, s.loc), loc=s.loc)]
        if isinstance(s, ir.StmtExpr) and isinstance(s.expr, ir.ExprAwait):
            call = s.expr.value
            if isinstance(call, ir.ExprCall) and isinstance(call.func, ir.ExprAttribute) \
                    and call.func.attr == "get" and len(call.args) == 1:
                # await p.get(x)  ->  x = await p.get()
                get = ir.ExprCall(func=self.expr(call.func), args=[])
                return [ir.StmtAssign(targets=[self.expr(call.args[0])],
                                      value=ir.ExprAwait(value=get), loc=s.loc)]
        if isinstance(s, ir.StmtExpr) and isinstance(s.expr, ir.ExprCall) \
                and isinstance(s.expr.func, (ir.ExprRefLocal, ir.ExprRefUnresolved)) \
                and s.expr.func.name == "tick":
            return []
        if isinstance(s, ir.StmtFor):
            return [self.for_(s)]
        if isinstance(s, (ir.StmtIf, ir.StmtWhile)):
            kw = {f.name: getattr(s, f.name) for f in dc.fields(s) if f.init}
            kw["test"] = self.expr(s.test)
            kw["body"] = self.stmts(s.body)
            kw["orelse"] = self.stmts(s.orelse)
            if isinstance(s, ir.StmtIf) and not kw["body"] and not kw["orelse"] \
                    and not _has_call(s.test):
                return []       # e.g. `if (...) tick(this);` once tick is dropped
            return [type(s)(**kw)]
        return [self.generic(s)]

    def for_(self, s: ir.StmtFor) -> ir.Stmt:
        it = s.iter
        args = list(it.args) if isinstance(it, ir.ExprCall) else []
        name = getattr(it.func, "name", None) if isinstance(it, ir.ExprCall) else None
        vals = [a.value for a in args if isinstance(a, ir.ExprConstant)
                and isinstance(a.value, int) and not isinstance(a.value, bool)]
        if name != "range" or len(vals) != len(args) or not 1 <= len(vals) <= 3 or s.orelse:
            raise StaticSubsetError("a for loop must run over range() with constant bounds", s.loc)
        start, stop, step = (vals + [1])[:3] if len(vals) > 1 else (0, vals[0], 1)
        if step == 0:
            raise StaticSubsetError("range() step is 0", s.loc)
        count = max(0, -(-(stop - start) // step))
        body = self.stmts(s.body)
        if start == 0 and step == 1:
            return ir.StmtRepeat(count=_const(count), iterator=s.target, body=body, loc=s.loc)
        self._n += 1
        k = ir.ExprRefLocal(name=f"__for{self._n}")
        val = ir.ExprBin(lhs=_const(start), op=ir.BinOp.Add,
                         rhs=ir.ExprBin(lhs=k, op=ir.BinOp.Mult, rhs=_const(step)))
        return ir.StmtRepeat(count=_const(count), iterator=k, loc=s.loc,
                             body=[ir.StmtAnnAssign(target=s.target, annotation=_const(None),
                                                ir_type=ir.DataTypeInt(bits=32, signed=True),
                                                value=val)] + body)


def _has_call(x) -> bool:
    if isinstance(x, (ir.ExprCall, ir.ExprAwait)):
        return True
    if isinstance(x, list):
        return any(_has_call(y) for y in x)
    if dc.is_dataclass(x) and isinstance(x, ir.Base):
        return any(_has_call(getattr(x, f.name)) for f in dc.fields(x)
                   if isinstance(getattr(x, f.name), (ir.Base, list)))
    return False


def var_of(e: ir.Expr) -> Optional[Tuple[str, str]]:
    if isinstance(e, ir.ExprRefLocal):
        return ("local", e.name)
    if isinstance(e, ir.ExprRefParam):
        return ("param", e.name)
    return None


def _const_array(c) -> ir.Expr:
    """A ProcConst (an SV localparam array) as an array literal of sized elements."""
    if min(c.left, c.right) != 0:
        raise StaticSubsetError(f"constant array {c.name!r} [{c.left}:{c.right}] must "
                                f"start at index 0", getattr(c, "loc", None))
    dt = c.datatype
    if not isinstance(dt, ir.DataTypeInt):
        raise StaticSubsetError(f"constant array {c.name!r}: elements must be integers",
                                getattr(c, "loc", None))
    vals = list(c.values) if c.left <= c.right else list(reversed(c.values))
    et = ir.DataTypeInt(bits=dt.bits, signed=dt.signed)
    return ir.ExprList(elts=[ir.ExprCast(target_type=et, value=_const(int(v) & ((1 << dt.bits) - 1)))
                             for v in vals])


def normalize(comp: ir.DataTypeComponent, roots: Sequence[ir.Base],
              type_m: Optional[Dict[str, ir.Base]] = None) -> ir.DataTypeComponent:
    """A copy of the fe-sv component *comp* in ``lower_component``'s shape."""
    types = _Types(roots, type_m)
    fields: List[ir.Field] = []
    for e in getattr(comp, "api_endpoints", []) or []:
        cls = _ENDPOINTS.get(e.api)
        if cls is None:
            raise StaticSubsetError(f"endpoint {e.name!r}: API {e.api!r} is not a channel "
                                    f"(fw_get_if/fw_put_if)", getattr(e, "loc", None))
        et = types.flat((e.api_params or {}).get("T"), getattr(e, "loc", None))
        if et is None:
            raise StaticSubsetError(f"endpoint {e.name!r} has no element type", getattr(e, "loc", None))
        fields.append(ir.Field(name=e.name, kind=ir.FieldKind.Port, datatype=cls(element_type=et)))
    ports: Dict[str, object] = {f.name: i for i, f in enumerate(fields)}
    base = len(fields)
    # Wires (FieldInOut) of a per-cycle block become level channels: an input
    # is got once at the top of each activation into a local; an output keeps
    # its value in a state field, put once at the top of each activation, so
    # the pin shows the register (as the SV always_ff does), not its next value.
    # Pragma ``fw_wire`` asks codegen not to flop them (``codegen_flags``).
    wires = [(i, f) for i, f in enumerate(comp.fields) if isinstance(f, ir.FieldInOut)]
    field_m: Dict[int, ir.Expr] = {}
    wire_in: List[ir.Stmt] = []
    wire_out: List[ir.Stmt] = []
    wire_ports: List[ir.Field] = []
    for i, f in enumerate(comp.fields):
        g = copy.copy(f)
        g.datatype = types.flat(f.datatype, f.loc)
        if isinstance(f, ir.FieldInOut):
            if f.is_inout:
                raise StaticSubsetError(f"wire {f.name!r} is inout; XLS takes in or out", f.loc)
            g = ir.Field(name=f"{f.name}__q", datatype=g.datatype, loc=f.loc)
        fields.append(g)
    for i, f in enumerate(comp.fields):
        ports.setdefault(f.name, base + i)
    for i, f in wires:
        dt = types.flat(f.datatype, f.loc)
        pi = len(fields) + len(wire_ports)
        cls = ir.DataTypePutIF if f.is_out else ir.DataTypeGetIF
        wire_ports.append(ir.Field(name=f.name, kind=ir.FieldKind.Port, loc=f.loc,
                                   datatype=cls(element_type=dt),
                                   pragmas={"fw_flow": "level", "fw_wire": True}))
        pref = ir.ExprAttribute(value=ir.ExprRefField(base=ir.TypeExprRefSelf(), index=pi),
                                attr="put" if f.is_out else "get")
        if f.is_out:
            wire_out.append(ir.StmtExpr(expr=ir.ExprAwait(value=ir.ExprCall(func=pref, args=[
                ir.ExprRefField(base=ir.TypeExprRefSelf(), index=base + i)]))))
        else:
            loc_ = ir.ExprRefLocal(name=f"{f.name}__in")
            field_m[i] = loc_
            ports[f.name] = loc_
            wire_in += [ir.StmtAnnAssign(target=loc_, annotation=ir.ExprRefUnresolved(name=""),
                                         ir_type=dt, value=None),
                        ir.StmtAssign(targets=[copy.copy(loc_)], value=ir.ExprAwait(
                            value=ir.ExprCall(func=pref, args=[])))]
    field_m.update({i: ir.ExprRefField(base=ir.TypeExprRefSelf(), index=base + i)
                    for i in range(len(comp.fields)) if i not in field_m and base})
    fields += wire_ports

    blocks = [b for b in comp.proc_blocks if b.kind in (ir.ProcKind.TASK, ir.ProcKind.STEP)]
    if len(blocks) != 1:
        raise StaticSubsetError(f"component {comp.name!r} has {len(blocks)} task/step blocks; "
                                f"XLS takes one run()", comp.loc)
    blk = blocks[0]
    pfuncs = [f for f in (getattr(comp, "proc_funcs", []) or []) if isinstance(f, ir.Function)]
    others = [f for f in comp.functions if isinstance(f, ir.Function)]
    fnames = {f.name for f in pfuncs + others}
    consts = {c.name: _const_array(c) for c in (getattr(comp, "proc_consts", []) or [])}

    out_fns: List[ir.Function] = []
    for f in pfuncs + others:
        vars = {("param", a.arg): a.datatype for a in (f.args.args if f.args else [])}
        rw = _Rewriter(types, {}, fnames, vars, consts)
        g = copy.copy(f)
        if f.args is not None:
            g.args = copy.copy(f.args)
            g.args.args = []
            for a in f.args.args:
                a2 = copy.copy(a)
                a2.datatype = types.flat(a.datatype, a.loc or f.loc)
                g.args.args.append(a2)
        g.returns = types.flat(f.returns, f.loc)
        g.body = rw.stmts(f.body)
        out_fns.append(g)

    rw = _Rewriter(types, ports, fnames, {}, consts, field_m)
    body = rw.stmts(blk.body)
    md: dict = {}
    if wires and blk.kind != ir.ProcKind.STEP:
        raise StaticSubsetError(f"component {comp.name!r}: wires (in/out fields) need a "
                                f"per-cycle (STEP) block", blk.loc)
    if blk.kind == ir.ProcKind.STEP:
        body = [ir.StmtWhile(test=ir.ExprConstant(value=True), body=wire_in + wire_out + body)]
        md["fw_step"] = True
    run = ir.Function(name="run", body=body, is_async=True, metadata=md, loc=blk.loc)
    return size_component(ir.DataTypeComponent(name=comp.name, super=None, fields=fields,
                                               functions=[run] + out_fns, loc=comp.loc))


# -- SV expression sizing (IEEE 1800 11.6, 11.8) ------------------------------
# lower_fn wants every operator's operands the same width ("the front end
# casts"); fe-sv keeps SV's rules, where the context sizes an expression.
# This pass inserts the casts: unsized literals are 32-bit signed, an
# assignment sizes its right side to max(lhs, rhs) and then truncates.

_CTX_BIN = {ir.BinOp.Add, ir.BinOp.Sub, ir.BinOp.Mult, ir.BinOp.Div, ir.BinOp.Mod,
            ir.BinOp.BitAnd, ir.BinOp.BitOr, ir.BinOp.BitXor}
_SHIFTS = {ir.BinOp.LShift, ir.BinOp.RShift, ir.BinOp.ARShift}
_CTX_UN = {ir.UnaryOp.Invert, ir.UnaryOp.USub, ir.UnaryOp.UAdd}


class _Sizer:
    def __init__(self, comp: ir.DataTypeComponent, fns: Dict[str, ir.Function]):
        from .width import from_ir
        self.from_ir = from_ir
        self.comp = comp
        self.fns = fns
        self.vars: Dict[Tuple[str, str], object] = {}

    def ty(self, dt, loc=None):
        return self.from_ir(dt, loc)

    def _int(self, w: int, s: bool):
        from .width import IntT
        return IntT(w, s)

    # -- the self-determined type ---------------------------------------------
    def st(self, e: ir.Expr):
        from .width import ArrT, BIT
        if isinstance(e, ir.ExprConstant):
            v = e.value
            if isinstance(v, bool):
                return BIT
            if e.width:
                return self._int(e.width, bool(e.signed))
            return self._int(max(32, int(v).bit_length() + (1 if e.signed is not False else 0)),
                             e.signed is not False)
        k = var_of(e)
        if k is not None:
            return self.vars[k]
        if isinstance(e, ir.ExprRefField):
            f = self.comp.fields[e.index]
            dt = f.datatype
            return self.ty(getattr(dt, "element_type", None) or dt, f.loc) \
                if isinstance(dt, (ir.DataTypeGetIF, ir.DataTypePutIF)) else self.ty(dt, f.loc)
        if isinstance(e, ir.ExprCall):
            fn = self.fns.get(getattr(e.func, "name", None))
            if fn is not None and fn.returns is not None:
                return self.ty(fn.returns, fn.loc)
            return BIT
        if isinstance(e, ir.ExprBin):
            a, b = self.st(e.lhs), self.st(e.rhs)
            if e.op in _CTX_BIN:
                return self._int(max(a.width, b.width), a.signed and b.signed)
            if e.op in _SHIFTS:
                return a
            return BIT
        if isinstance(e, ir.ExprUnary):
            return self.st(e.operand) if e.op in _CTX_UN else BIT
        if isinstance(e, ir.ExprIfExp):
            a, b = self.st(e.body), self.st(e.orelse)
            if isinstance(a, ArrT):
                return a
            return self._int(max(a.width, b.width), a.signed and b.signed)
        if isinstance(e, ir.ExprConcat):
            return self._int(sum(self.st(v).width for v in e.values), False)
        if isinstance(e, ir.ExprReplicate):
            return self._int(e.count * self.st(e.value).width, False)
        if isinstance(e, ir.ExprPartSelect):
            return self._int(e.width, False)
        if isinstance(e, ir.ExprSubscript):
            t = self.st(e.value)
            return t.elem if isinstance(t, ArrT) else BIT
        if isinstance(e, ir.ExprCast):
            return self.ty(e.target_type, e.loc)
        if isinstance(e, ir.ExprSigned):
            return self._int(self.st(e.value).width, True)
        if isinstance(e, ir.ExprList):
            return ArrT(self.st(e.elts[0]), len(e.elts))
        return BIT    # compare, bool, ...

    # -- rewrite *e* to width *w*, signedness *s* (context-determined) ----------
    def cast(self, e: ir.Expr, t, w: int, s: bool) -> ir.Expr:
        if isinstance(e, ir.ExprConstant) and isinstance(e.value, int) \
                and not isinstance(e.value, bool):
            v = int(e.value) & ((1 << t.width) - 1)
            if t.signed and v >> (t.width - 1) and s:
                v -= 1 << t.width
            v &= (1 << w) - 1
            return ir.ExprCast(target_type=ir.DataTypeInt(bits=w, signed=s),
                               value=ir.ExprConstant(value=v))
        if t.width == w:
            return e
        if t.signed and not s:
            # an unsigned context zero-extends a signed operand
            e = ir.ExprCast(target_type=ir.DataTypeInt(bits=t.width, signed=False), value=e)
        return ir.ExprCast(target_type=ir.DataTypeInt(bits=w, signed=s and t.signed), value=e)

    def fit(self, e: ir.Expr, w: int, s: bool) -> ir.Expr:
        from .width import ArrT
        t = self.st(e)
        if isinstance(t, ArrT):
            return self.self_(e)
        if isinstance(e, ir.ExprBin) and e.op in _CTX_BIN:
            return ir.ExprBin(lhs=self.fit(e.lhs, w, s), op=e.op, rhs=self.fit(e.rhs, w, s), loc=e.loc)
        if isinstance(e, ir.ExprBin) and e.op in _SHIFTS:
            return ir.ExprBin(lhs=self.fit(e.lhs, w, s), op=e.op, rhs=self.self_(e.rhs), loc=e.loc)
        if isinstance(e, ir.ExprUnary) and e.op in _CTX_UN:
            return ir.ExprUnary(op=e.op, operand=self.fit(e.operand, w, s), loc=e.loc)
        if isinstance(e, ir.ExprIfExp):
            return ir.ExprIfExp(test=self.self_(e.test), body=self.fit(e.body, w, s),
                                orelse=self.fit(e.orelse, w, s), loc=e.loc)
        return self.cast(self.self_(e), t, w, s)

    def self_(self, e: ir.Expr) -> ir.Expr:
        """*e* sized by itself; its operands as SV sizes them."""
        from .width import ArrT
        if isinstance(e, ir.ExprConstant) and not isinstance(e.value, bool) \
                and isinstance(e.value, int):
            t = self.st(e)
            return self.cast(e, t, t.width, t.signed)
        if isinstance(e, (ir.ExprBin, ir.ExprUnary, ir.ExprIfExp)) and (
                getattr(e, "op", None) in _CTX_BIN | _SHIFTS | _CTX_UN or isinstance(e, ir.ExprIfExp)):
            t = self.st(e)
            if not isinstance(t, ArrT):
                return self.fit(e, t.width, t.signed)
        if isinstance(e, ir.ExprBin):     # logical && ||: operands self-determined
            return ir.ExprBin(lhs=self.self_(e.lhs), op=e.op, rhs=self.self_(e.rhs), loc=e.loc)
        if isinstance(e, ir.ExprCompare):
            a, b = self.st(e.left), self.st(e.comparators[0])
            if isinstance(a, ArrT) or isinstance(b, ArrT):
                return e
            w, s = max(a.width, b.width), a.signed and b.signed
            return ir.ExprCompare(left=self.fit(e.left, w, s), ops=list(e.ops),
                                  comparators=[self.fit(e.comparators[0], w, s)], loc=e.loc)
        if isinstance(e, ir.ExprBool):
            return ir.ExprBool(op=e.op, values=[self.self_(v) for v in e.values], loc=e.loc)
        if isinstance(e, ir.ExprUnary):
            return ir.ExprUnary(op=e.op, operand=self.self_(e.operand), loc=e.loc)
        if isinstance(e, ir.ExprConcat):
            return ir.ExprConcat(values=[self.self_(v) for v in e.values], loc=e.loc)
        if isinstance(e, ir.ExprReplicate):
            return ir.ExprReplicate(count=e.count, value=self.self_(e.value), loc=e.loc)
        if isinstance(e, ir.ExprPartSelect):
            return ir.ExprPartSelect(value=self.self_(e.value), base=self.self_(e.base),
                                     width=e.width, loc=e.loc)
        if isinstance(e, ir.ExprSubscript):
            return ir.ExprSubscript(value=self.self_(e.value), slice=self.self_(e.slice), loc=e.loc)
        if isinstance(e, ir.ExprCast):
            return ir.ExprCast(target_type=e.target_type, value=self.self_(e.value), loc=e.loc)
        if isinstance(e, ir.ExprSigned):
            return ir.ExprSigned(value=self.self_(e.value), loc=e.loc)
        if isinstance(e, ir.ExprCall):
            fn = self.fns.get(getattr(e.func, "name", None))
            if fn is None:
                return e
            ps = fn.args.args if fn.args else []
            args = [self.assign_to(a, self.ty(p.datatype, p.loc)) for a, p in zip(e.args, ps)]
            return ir.ExprCall(func=e.func, args=args + list(e.args[len(ps):]), loc=e.loc)
        if isinstance(e, ir.ExprAwait):
            c = e.value
            if isinstance(c, ir.ExprCall) and isinstance(c.func, ir.ExprAttribute) \
                    and c.func.attr == "put" and len(c.args) == 1:
                ft = self.st(c.func.value)
                return ir.ExprAwait(value=ir.ExprCall(func=c.func, args=[
                    self.assign_to(c.args[0], ft)]), loc=e.loc)
            return e
        return e

    def assign_to(self, e: ir.Expr, want) -> ir.Expr:
        from .width import ArrT
        if isinstance(want, ArrT) or isinstance(e, ir.ExprAwait):
            return self.self_(e)
        t = self.st(e)
        if isinstance(t, ArrT):
            return self.self_(e)
        w = max(want.width, t.width)
        x = self.fit(e, w, t.signed)
        if w != want.width:
            x = ir.ExprCast(target_type=ir.DataTypeInt(bits=want.width, signed=want.signed), value=x)
        return x

    def target_t(self, tgt: ir.Expr):
        from .width import ArrT, BIT
        if isinstance(tgt, ir.ExprConcat):
            return self._int(sum(self.target_t(v).width for v in tgt.values), False)
        if isinstance(tgt, ir.ExprPartSelect):
            return self._int(tgt.width, False)
        if isinstance(tgt, ir.ExprSubscript):
            t = self.target_t(tgt.value)
            return t.elem if isinstance(t, ArrT) else BIT
        return self.st(tgt)

    # -- statements ------------------------------------------------------------
    def stmts(self, body):
        return [self.stmt(s) for s in body]

    def stmt(self, s: ir.Stmt) -> ir.Stmt:
        if isinstance(s, ir.StmtAnnAssign):
            t = self.ty(s.ir_type, s.loc)
            self.vars[var_of(s.target)] = t
            v = None if s.value is None else self.assign_to(s.value, t)
            return ir.StmtAnnAssign(target=s.target, annotation=s.annotation, value=v,
                                    ir_type=s.ir_type, loc=s.loc)
        if isinstance(s, ir.StmtAssign):
            tgt = s.targets[0]
            if isinstance(s.value, ir.ExprAwait):
                return s
            t = self.target_t(tgt)
            return ir.StmtAssign(targets=[self.lvalue(tgt)], value=self.assign_to(s.value, t),
                                 loc=s.loc)
        if isinstance(s, ir.StmtExpr):
            return ir.StmtExpr(expr=self.self_(s.expr), loc=s.loc)
        if isinstance(s, (ir.StmtIf, ir.StmtWhile)):
            return type(s)(test=self.self_(s.test), body=self.stmts(s.body),
                           orelse=self.stmts(s.orelse), loc=s.loc)
        if isinstance(s, ir.StmtRepeat):
            k = var_of(s.iterator) if s.iterator is not None else None
            if k is not None and k not in self.vars:
                self.vars[k] = self._int(32, True)
            return ir.StmtRepeat(count=s.count, iterator=s.iterator, body=self.stmts(s.body),
                                 loc=s.loc)
        if isinstance(s, ir.StmtReturn) and s.value is not None and self.ret is not None:
            return ir.StmtReturn(value=self.assign_to(s.value, self.ret), loc=s.loc)
        return s

    def lvalue(self, tgt: ir.Expr) -> ir.Expr:
        if isinstance(tgt, ir.ExprPartSelect):
            return ir.ExprPartSelect(value=self.lvalue(tgt.value), base=self.self_(tgt.base),
                                     width=tgt.width, loc=tgt.loc)
        if isinstance(tgt, ir.ExprSubscript):
            return ir.ExprSubscript(value=self.lvalue(tgt.value), slice=self.self_(tgt.slice),
                                    loc=tgt.loc)
        if isinstance(tgt, ir.ExprConcat):
            return ir.ExprConcat(values=[self.lvalue(v) for v in tgt.values], loc=tgt.loc)
        return tgt

    def function(self, f: ir.Function) -> None:
        self.vars = {("param", a.arg): self.ty(a.datatype, a.loc or f.loc)
                     for a in (f.args.args if f.args else [])}
        self.ret = self.ty(f.returns, f.loc) if f.returns is not None else None
        f.body = self.stmts(f.body)


def size_component(comp: ir.DataTypeComponent) -> ir.DataTypeComponent:
    """Insert the casts SV's sizing rules imply, in place."""
    fns = {f.name: f for f in comp.functions}
    sz = _Sizer(comp, fns)
    for f in comp.functions:
        sz.function(f)
    return comp
