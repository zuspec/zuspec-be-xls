"""from_fesv: fw-hdl-fe-sv's description of run() reaches lower_component."""
import pytest

import zuspec.ir.core as ir
from zuspec.be.xls.from_fesv import normalize, wants_normalize
from zuspec.be.xls.lower_proc import codegen_flags
from zuspec.be.xls.width import StaticSubsetError
from harness import run_comp
from irb import bop, cmp, s, u


def lr(name):
    return ir.ExprRefLocal(name=name)


def k(v, w=0, signed=None):
    return ir.ExprConstant(value=v, width=w, signed=signed)


def decl(name, dt, v=None):
    return ir.StmtAnnAssign(target=lr(name), annotation=ir.ExprRefUnresolved(name=""),
                            ir_type=dt, value=v)


def port(name):
    return ir.ExprHierarchical(elements=[ir.ExprHierarchicalElem(name=name)])


def await_(pname, meth, arg):
    return ir.StmtExpr(expr=ir.ExprAwait(value=ir.ExprCall(
        func=ir.ExprAttribute(value=port(pname), attr=meth), args=[arg])))


def assign(t, v):
    return ir.StmtAssign(targets=[t], value=v)


def endpoint(name, api, t):
    return ir.ApiEndpoint(name=name, kind="port", api=api, api_params={"T": t})


PAIR = ir.DataTypeStruct(name="pkg::pair_t", super=None, fields=[
    ir.Field(name="hi", datatype=u(8)), ir.Field(name="lo", datatype=u(8))])


def fesv_comp(tbl_left=0, tbl_right=3, tbl=(1, 2, 3, 4), for_args=(0, 4, 1)):
    """SV, as fe-sv describes it:

        localparam bit [3:0] TBL [0:3] = '{1, 2, 3, 4};
        function bit [15:0] add(bit [15:0] a, bit [7:0] b); return a + b; endfunction
        task run();
          int n = 1; pair_t r; bit [15:0] acc;
          forever begin
            req.get(r);
            acc = add(r.hi, r.lo);
            for (int i = 0; i < 4; i++) begin
              acc = acc + TBL[i];
              if (n != 0 && (i + 1) % n == 0) tick(this);
            end
            rsp.put(acc);
          end
        endtask
    """
    add = ir.Function(name="add", returns=u(16), args=ir.Arguments(args=[
        ir.Arg(arg="a", datatype=u(16)), ir.Arg(arg="b", datatype=u(8))]),
        body=[ir.StmtReturn(value=bop(lr("a"), "Add", lr("b")))])
    i = lr("i")
    tick_if = ir.StmtIf(
        test=ir.ExprBool(op=ir.BoolOp.And, values=[
            cmp(lr("n"), "NotEq", k(0)),
            cmp(bop(bop(i, "Add", k(1)), "Mod", lr("n")), "Eq", k(0))]),
        body=[ir.StmtExpr(expr=ir.ExprCall(func=ir.ExprRefUnresolved(name="tick"),
                                           args=[ir.ExprRefUnresolved(name="this")]))],
        orelse=[])
    loop = ir.StmtFor(target=i, iter=ir.ExprCall(func=ir.ExprRefUnresolved(name="range"),
                                                  args=[k(v) for v in for_args]),
                      body=[assign(lr("acc"), bop(lr("acc"), "Add", ir.ExprSubscript(
                          value=ir.ExprRefParam(name="TBL"), slice=i))), tick_if],
                      orelse=[])
    body = [
        decl("n", s(32), k(1, 32, True)),
        decl("r", ir.DataTypeRef(ref_name="pkg::pair_t")),
        decl("acc", u(16)),
        ir.StmtWhile(test=k(True), body=[
            await_("req", "get", lr("r")),
            assign(lr("acc"), ir.ExprCall(func=lr("add"), args=[
                ir.ExprAttribute(value=lr("r"), attr="hi"),
                ir.ExprAttribute(value=lr("r"), attr="lo")])),
            loop,
            await_("rsp", "put", lr("acc"))]),
    ]
    comp = ir.DataTypeComponent(name="sumt", super=None, fields=[], functions=[])
    comp.api_endpoints = [endpoint("req", "fw_get_if", ir.DataTypeRef(ref_name="pkg::pair_t")),
                          endpoint("rsp", "fw_put_if", u(16))]
    comp.proc_blocks = [ir.ProcBlock(name="run", kind=ir.ProcKind.TASK, body=body)]
    comp.proc_funcs = [add]
    comp.proc_consts = [ir.ProcConst(name="TBL", datatype=u(4), left=tbl_left,
                                     right=tbl_right, values=list(tbl))]
    return comp


def test_fesv_run_lowers_and_computes():
    comp = fesv_comp()
    assert wants_normalize(comp)
    n = normalize(comp, [comp, PAIR])
    # ports from endpoints, struct flattened to 16 bits
    assert [type(f.datatype).__name__ for f in n.fields[:2]] == ["DataTypeGetIF", "DataTypePutIF"]
    assert n.fields[0].datatype.element_type.bits == 16
    run = n.functions[0]
    loop = run.body[-1].body[2]
    assert isinstance(loop, ir.StmtRepeat)
    assert len(loop.body) == 1              # the tick-only `if` is gone (no `%` left)
    _, r = run_comp(n, {"req": [(3 << 8) | 5, (200 << 8) | 100]})
    assert r.outputs["rsp"] == [3 + 5 + 10, 200 + 100 + 10]


def test_descending_const_array_is_indexed_from_zero():
    # TBL [3:0] = '{1, 2, 3, 4}: TBL[0] == 4 ... the sum is the same; TBL[0] alone differs
    comp = fesv_comp(tbl_left=3, tbl_right=0, for_args=(1,))
    _, r = run_comp(normalize(comp, [comp, PAIR]), {"req": [0]})
    assert r.outputs["rsp"] == [4]


def test_for_loop_with_start_and_step():
    comp = fesv_comp(for_args=(1, 4, 2))     # i = 1, 3
    _, r = run_comp(normalize(comp, [comp, PAIR]), {"req": [0]})
    assert r.outputs["rsp"] == [2 + 4]


def test_const_array_not_from_zero_is_rejected():
    comp = fesv_comp(tbl_left=1, tbl_right=4)
    with pytest.raises(StaticSubsetError, match="index 0"):
        normalize(comp, [comp, PAIR])


def self_f(i):
    return ir.ExprRefField(base=ir.TypeExprRefSelf(), index=i)


def wire_comp():
    """A per-cycle block on wires:

        input bit [7:0] a; input bit en; output bit [7:0] y;
        always_ff @(posedge clk) if (en) y <= y + a;
    """
    fields = [ir.FieldInOut(name="a", datatype=u(8), is_out=False),
              ir.FieldInOut(name="en", datatype=u(1), is_out=False),
              ir.FieldInOut(name="y", datatype=u(8), is_out=True)]
    body = [ir.StmtIf(test=self_f(1), body=[assign(self_f(2), bop(self_f(2), "Add", self_f(0)))],
                      orelse=[])]
    comp = ir.DataTypeComponent(name="accw", super=None, fields=fields, functions=[])
    comp.proc_blocks = [ir.ProcBlock(name="step", kind=ir.ProcKind.STEP, body=body)]
    return comp


def test_step_block_wires_are_level_channels():
    comp = wire_comp()
    n = normalize(comp, [comp])
    lv = [f for f in n.fields if f.pragmas.get("fw_flow") == "level"]
    assert [(f.name, type(f.datatype).__name__) for f in lv] == [
        ("a", "DataTypeGetIF"), ("en", "DataTypeGetIF"), ("y", "DataTypePutIF")]
    pkg, r = run_comp(n, {"a": [1, 2, 3], "en": [1, 0, 1]})
    assert {c.name: c.kind for c in pkg.procs[0].channels}["y"] == "single_value"
    # y shows the register at each cycle (before that cycle's update), as the SV does
    assert r.outputs["y"] == [0, 1, 1]
    # and codegen must not flop the wires, or each would lag a cycle
    assert "--flop_single_value_channels=false" in codegen_flags(n, pkg)


def test_written_input_wire_is_rejected():
    comp = wire_comp()
    comp.proc_blocks[0].body = [assign(self_f(0), k(1))]
    with pytest.raises(StaticSubsetError, match="input wire"):
        normalize(comp, [comp])
