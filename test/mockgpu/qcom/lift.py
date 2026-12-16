import array, functools, hashlib, itertools, math, pathlib
from typing import Any, Callable
from tinygrad.codegen import to_program
from tinygrad.device import Device
from tinygrad.dtype import dtypes, AddrSpace
from tinygrad.helpers import Context, DEV, dedup, diskcache_get, diskcache_put, getenv, unwrap
from tinygrad.renderer import TinyELF
from tinygrad.runtime.autogen import mesa
from tinygrad.uop.ops import UOp, Ops, KernelInfo
from test.mockgpu.lifter import CFGRegion, emit_instruction, cfg_regions, emu_loop_active
from test.mockgpu.qcom.emu import (Dispatch, Inst, Cat0, Cat1, Cat2, Cat3, Cat4, Cat5, Cat7, Load, Store, Ibo, decode_inst, NREGS, A0, P0,
  NCONSTS, MAX_LOCAL, MAX_IMGS, IMG_META, MAX_CALLS, INVALID_REG, HALF_TYPES, _pack_images, FMAD_OPS, FMISC_IDX, INT_IDX, SFU_IDX, CMPS, CMPV,
  BITWISE, SIGNED_IOPS, ERRS, REG_INIT, I32, U32, U16, U8, U64, I64, F32, F64, F16, I8, I16, TRUE, RTZ, _c, _ci, _not, _cb, _all1, _fu, _ftz_u, _ftz,
  _cnan_u, _cov_to_float, _clz_u, _fminmax, _sat_f)

# a wave is the whole workgroup: per lane state is laid out [slot * n + lane], every body loops the lanes whose pc is its block's
R = UOp.param(-1, U32, NREGS * MAX_LOCAL, name="r")
H = UOp.param(-1, U16, NREGS * MAX_LOCAL, name="h")
PCS = UOp.param(-1, I32, MAX_LOCAL, name="pcs")
LCTX = UOp.param(-1, I32, 2, name="lctx") # lane count and the pc of the block running, read by every body instead of passed to every call
VMEM = UOp.param(-1, U8, 1 << 46, name="vmem")
CONSTS = UOp.param(-1, U32, NCONSTS, name="consts")
LMEM = UOp.param(-1, U8, 1 << 16, name="lmem")
ERR = UOp.param(-1, I32, 2, name="err")
VMEM16, VMEM32 = UOp.param(-1, U16, 1 << 45, name="vmem16"), UOp.param(-1, U32, 1 << 44, name="vmem32")
TEXM, IBOM = UOp.param(-1, U64, MAX_IMGS * IMG_META, name="texm"), UOp.param(-1, U64, MAX_IMGS * IMG_META, name="ibom")
CALLS = UOp.param(-1, I32, (MAX_CALLS + 1) * MAX_LOCAL, name="calls") # per lane: depth, then the return stack
COND_TAKEN, COND_NOT_TAKEN, UNCOND = range(3)
BRANCHES = {mesa.OPC_JUMP, mesa.OPC_BR, mesa.OPC_BRAO, mesa.OPC_BRAA, mesa.OPC_PREDT, mesa.OPC_PREDF}
QCOM_LIFT_CHECK = getenv("QCOM_LIFT_CHECK")

Path = tuple[str|int, ...]
def _resolve(i:Inst, path:Path) -> int:
  v:Any = i
  for p in path: v = v[p] if isinstance(p, int) else getattr(v, p)
  return v

class _Lift:
  """Lowers one instruction to UOps. Numbers that only vary between instances (registers, immediates, offsets, pc) are variables, recorded
  as a path into the instruction, so instructions that differ only in those share one body."""
  def __init__(self, i:Inst, merged:bool, demote:bool, pvt:UOp, lmem_size:int, n_tex:int, n_ibo:int):
    self.i, self.merged, self.demote, self.pvt, self.lmem_size, self.n_tex, self.n_ibo = i, merged, demote, pvt, lmem_size, n_tex, n_ibo
    self.stores:list[UOp] = []
    self.k = 0 # the (rpt) iteration being lowered
    self.dyn:dict[UOp, tuple[Path, int, bool]] = {} # path, offset, whether the iteration number adds to it
  def var(self, path:Path, add:int=0, it:bool=False) -> UOp:
    p = UOp.variable(f"v{len(self.dyn)}", 0, 0xFFFFFFFF, U32)
    self.dyn[p] = (path, add, it)
    return p
  def num(self, path:Path, add:int, it:bool) -> int: return _resolve(self.i, path) + add + (self.k if it else 0)
  def lanes(self) -> None:
    self.n = LCTX.index(_ci(0)).load()
    self.lane = UOp.range(self.n, 0, dtype=dtypes.int)
    self.act = PCS.index(self.lane).load().eq(LCTX.index(_ci(1)).load())
  def ridx(self, slot:UOp) -> UOp: return slot * self.n + self.lane
  def ld(self, buf:UOp, idx:UOp) -> UOp: return buf.after(*self.stores).index(idx).load() if self.stores else buf.index(idx).load()
  def st(self, buf:UOp, idx:UOp, v:UOp, gate:UOp=TRUE) -> None:
    self.stores.append((buf.after(*self.stores) if self.stores else buf).index(idx.valid(self.act & gate)).store(v))
  def err(self, cond:UOp, msg:str) -> None:
    e0 = self.ld(ERR, _ci(0))
    do = cond & e0.eq(_ci(0))
    self.st(ERR, _ci(1), do.where(self.var(("pc",)).cast(I32), self.ld(ERR, _ci(1))))
    self.st(ERR, _ci(0), do.where(_ci(ERRS.index(msg)), e0))

  def rreg(self, path:Path, add:int=0, it:bool=False) -> UOp:
    return self.ld(R, self.ridx(self.var(path, add, it).cast(I32).minimum(_ci(NREGS - 1))))
  def hreg(self, path:Path, add:int=0, it:bool=False) -> UOp:
    if self.num(path, add, it) >= A0: return self.rreg(path, add, it).cast(U16)
    if not self.merged: return self.ld(H, self.ridx(self.var(path, add, it).cast(I32)))
    v = self.var(path, add, it)
    return (self.ld(R, self.ridx((v >> _c(1)).cast(I32))) >> ((v & _c(1)) * _c(16))).cast(U16)
  def wdst(self, half:bool, v:UOp) -> None: self.wreg(("dst",), 0, half, v, it=True)
  def wreg(self, path:Path, add:int, half:bool, v:UOp, it:bool=False) -> None:
    if not half or self.num(path, add, it) >= A0:
      return self.st(R, self.ridx(self.var(path, add, it).cast(I32).minimum(_ci(NREGS - 1))), v.cast(U32))
    if not self.merged: return self.st(H, self.ridx(self.var(path, add, it).cast(I32)), v.cast(U16))
    r = self.var(path, add, it)
    idx, sh = self.ridx((r >> _c(1)).cast(I32)), (r & _c(1)) * _c(16)
    self.st(R, idx, (self.ld(R, idx) & ((_c(0xFFFF) << sh) ^ _c(0xFFFFFFFF))) | ((v.cast(U32) & _c(0xFFFF)) << sh))

  def src(self, n:int, k:int, half:bool, demote_f16:bool|None=None, is_float:bool=False) -> UOp:
    s, path, udt = self.i.srcs[n], ("srcs", n, "val"), U16 if half else U32
    if s.kind == "r": return self.hreg(path, 0, s.r) if half else self.rreg(path, 0, s.r)
    if s.kind == "i": return self.var(path).cast(udt)
    if s.kind == "rel":
      idx = self.ld(R, self.ridx(_ci(A0))).bitcast(I32) + self.var(path).bitcast(I32)
      self.err((idx < _ci(0)) | (idx >= _ci(NCONSTS)), "relative const out of range")
      return self.ld(CONSTS, idx.clamp(0, NCONSTS - 1)).cast(udt)
    cv = self.var(path, 0, s.r)
    if not half: return self.ld(CONSTS, cv.cast(I32).minimum(_ci(NCONSTS - 1)))
    if self.demote:
      c = self.ld(CONSTS, cv.cast(I32).minimum(_ci(NCONSTS - 1)))
      return c.bitcast(F32).cast(F16).bitcast(U16) if (is_float if demote_f16 is None else demote_f16) else c.cast(U16)
    return (self.ld(CONSTS, (cv >> _c(1)).cast(I32).minimum(_ci(NCONSTS - 1))) >> ((cv & _c(1)) * _c(16))).cast(U16)

  def fsrc(self, n:int, k:int, half:bool) -> UOp:
    fdt, udt = _fu(half)
    u, absneg = self.src(n, k, half, is_float=True), self.i.srcs[n].absneg
    if absneg & 2: u = u & _c(0x7FFF if half else 0x7FFFFFFF, udt)
    if absneg & 1: u = u ^ _c(0x8000 if half else 0x80000000, udt)
    return _ftz(u.bitcast(fdt), half)

  def isrc(self, n:int, k:int, half:bool, signed:bool, bitwise:bool) -> UOp:
    udt, sdt = (U16, I16) if half else (U32, I32)
    u, absneg = self.src(n, k, half), self.i.srcs[n].absneg
    if signed and absneg & 2: u = (u.bitcast(sdt) < _c(0, sdt)).where(_c(0, udt) - u, u)
    if absneg & 1: u = (u ^ _all1(half)) if bitwise else _c(0, udt) - u
    return u

  def sat_pack(self, fv:UOp, half:bool, sat:bool, dst_half:bool) -> UOp:
    if sat: fv = _sat_f(fv, half)
    if dst_half: return fv.bitcast(U16).cast(U32) if half else _cov_to_float(fv.cast(F64), True, RTZ).bitcast(U16).cast(U32)
    return fv.cast(F32).bitcast(U32) if half else fv.bitcast(U32)

  def cmp_out(self, b:UOp, udt, sat:bool, cmpv:bool) -> UOp:
    v = b.cast(udt)
    if sat: v = v ^ _c(1, udt)
    return (_c(0, udt) - v) if cmpv else v

  def alu(self, k:int) -> None:
    i = self.i
    assert isinstance(i, (Cat2, Cat3))
    half, nsrc = i.srcs[0].half, len(i.srcs)
    fdt, udt = _fu(half)
    if i.op in FMAD_OPS:
      a, b = self.fsrc(0, k, half), self.fsrc(1, k, half)
      if i.op == mesa.OPC_ADD_F: b, c = _c(1.0, fdt), b
      elif i.op == mesa.OPC_MUL_F: c = _c(-0.0, fdt)
      else: c = self.fsrc(2, k, half)
      r = _cnan_u(_ftz_u((_ftz(a * b, half) + c).bitcast(udt), half), half)
      out = self.sat_pack(r.bitcast(fdt), half, bool(i.sat), i.dst_half) if i.sat or i.dst_half != half else r.cast(U32)
      return self.wdst(i.dst_half, out)
    if i.op in FMISC_IDX:
      a, b, c = [self.fsrc(n, k, half) for n in range(nsrc)] + [_c(0.0, fdt)] * (3 - nsrc)
      z, one = _c(0.0, fdt), _c(1.0, fdt)
      if i.op in CMPS:
        assert isinstance(i, Cat2)
        cb = [a < b, (a < b) | a.eq(b), a > b, (a > b) | a.eq(b), a.eq(b), a.ne(b)][i.cond]
        return self.wdst(i.dst_half, self.cmp_out(cb, udt, bool(i.sat), i.op in CMPV).cast(U32))
      if i.op == mesa.OPC_MIN_F: fout = _fminmax(a, b, half, False)
      elif i.op == mesa.OPC_MAX_F: fout = _fminmax(a, b, half, True)
      elif i.op == mesa.OPC_SIGN_F: fout = a.ne(a).where(z, (a > z).where(one, (a < z).where(_c(-1.0, fdt), a)))
      elif i.op == mesa.OPC_ABSNEG_F: fout = a
      elif i.op in (mesa.OPC_FLOOR_F, mesa.OPC_TRUNC_F):
        tr = a.cast(F64).trunc()
        fout = ((a.cast(F64) < tr).where(tr - _c(1.0, F64), tr) if i.op == mesa.OPC_FLOOR_F else tr).cast(fdt)
      else: fout = ((b > z) | b.eq(z)).where(a, c)
      fu = _ftz_u(fout.bitcast(udt), half)
      if i.op != mesa.OPC_SEL_F32: fu = _cnan_u(fu, half)
      return self.wdst(i.dst_half, self.sat_pack(fu.bitcast(fdt), half, bool(i.sat), i.dst_half))
    bits, sdt = (16, I16) if half else (32, I32)
    au, bu, cu = [self.isrc(n, k, half, i.op in SIGNED_IOPS, i.op in BITWISE) for n in range(nsrc)] + [_c(0, udt)] * (3 - nsrc)
    ai, bi = au.bitcast(sdt), bu.bitcast(sdt)
    if i.op in CMPS:
      assert isinstance(i, Cat2)
      x, y = (ai, bi) if i.op in (mesa.OPC_CMPS_S, mesa.OPC_CMPV_S) else (au, bu)
      cb = [x < y, x <= y, x > y, x >= y, x.eq(y), x.ne(y)][i.cond]
      return self.wdst(i.dst_half, self.cmp_out(cb, udt, bool(i.sat), i.op in CMPV).cast(U32))
    sh, sha = bu & _c(bits - 1, udt), au & _c(bits - 1, udt)
    a32, b32, c32 = au.cast(U32), bu.cast(U32), cu.cast(U32)
    ms24 = (((a32 & _c(0xFFFFFF)) ^ _c(0x800000)) - _c(0x800000)) * (((b32 & _c(0xFFFFFF)) ^ _c(0x800000)) - _c(0x800000))
    vals = [
      lambda: (au + bu).cast(U32), lambda: (au - bu).cast(U32),
      lambda: (au & bu).cast(U32), lambda: (au | bu).cast(U32), lambda: (au ^ bu).cast(U32), lambda: (au ^ _all1(half)).cast(U32),
      lambda: (au << sh).cast(U32), lambda: (au >> sh).cast(U32), lambda: (ai >> sh.bitcast(sdt)).bitcast(udt).cast(U32),
      lambda: ((au >> sh) & _c(1, udt)).cast(U32),
      lambda: ms24, lambda: (a32 & _c(0xFFFFFF)) * (b32 & _c(0xFFFFFF)), lambda: (a32 & _c(0xFFFF)) * (b32 & _c(0xFFFF)),
      lambda: (((a32 & _c(0xFFFF)) * (b32 >> _c(16))) << _c(16)) + c32, lambda: ((a32 & _c(0xFFFF)) * (b32 & _c(0xFFFF))) + c32,
      lambda: ms24 + c32,
      lambda: bu.ne(_c(0, udt)).where(au, cu).cast(U32), lambda: (bi >= _c(0, sdt)).where(au, cu).cast(U32),
      lambda: ((bu >> sha) & cu).cast(U32), lambda: ((bu >> sha) | cu).cast(U32), lambda: ((bu << sha) | cu).cast(U32),
      lambda: ((bu << sha) & cu).cast(U32), lambda: ((bu & au) | cu).cast(U32),
      lambda: (au < bu).where(au, bu).cast(U32), lambda: (ai < bi).where(au, bu).cast(U32),
      lambda: (au > bu).where(au, bu).cast(U32), lambda: (ai > bi).where(au, bu).cast(U32), lambda: au.cast(U32),
      lambda: _clz_u(au, bits).cast(U32), lambda: (au + bu + cu).cast(U32)]
    out = vals[INT_IDX[i.op]]()
    if half and not i.dst_half and i.op in SIGNED_IOPS: out = out.cast(U16).bitcast(I16).cast(I32).bitcast(U32)
    self.wdst(i.dst_half, out)

  def sfu(self, k:int) -> None:
    i = self.i
    assert isinstance(i, Cat4)
    half = i.srcs[0].half
    x = self.fsrc(0, k, half).cast(F64)
    y = [lambda: _c(1.0, F64) / x, lambda: _c(1.0, F64) / x.sqrt(), x.log2, x.exp2, x.sin, x.sqrt][SFU_IDX[i.op]]().cast(F32)
    if half: out = self.sat_pack(_cnan_u(_cov_to_float(y.cast(F64), True, RTZ).bitcast(U16), True).bitcast(F16), True, bool(i.sat), i.dst_half)
    else: out = self.sat_pack(_cnan_u(_ftz_u(y.bitcast(U32), False), False).bitcast(F32), False, bool(i.sat), i.dst_half)
    self.wdst(i.dst_half, out)

  def mov(self, k:int) -> None:
    i = self.i
    assert isinstance(i, Cat1)
    src_half, dst_half = i.src_type in HALF_TYPES, i.dst_type in HALF_TYPES
    if i.op == mesa.OPC_SWZ:
      v0, v1 = self.src(0, 0, src_half).cast(U32), self.src(1, 0, src_half).cast(U32)
      self.wreg(("dst",), 0, dst_half, v0)
      return self.wreg(("dst2",), 0, dst_half, v1)
    raw = self.src(0, k, src_half, demote_f16=i.src_type == mesa.TYPE_F16).cast(U32)
    if i.src_type == i.dst_type and i.src_type not in (mesa.TYPE_U8, mesa.TYPE_U8_32): return self.wdst(dst_half, raw)
    st, dt = i.src_type, i.dst_type
    sb, si = raw.cast(U8).bitcast(I8), raw.cast(U16).bitcast(I16)
    if dt < mesa.TYPE_U16:
      s_f64 = [raw.cast(U16).bitcast(F16).cast(F64), raw.bitcast(F32).cast(F64), (raw & _c(0xFFFF)).cast(F64), raw.cast(F64),
               si.cast(F64), raw.bitcast(I32).cast(F64), sb.cast(F64), sb.cast(F64)][st]
      out = _cov_to_float(s_f64, dt == mesa.TYPE_F16, _cb(i.round == 1)).bitcast(U16 if dt == mesa.TYPE_F16 else U32).cast(U32)
    elif st < mesa.TYPE_U16:
      s_f64 = raw.cast(U16).bitcast(F16).cast(F64) if st == mesa.TYPE_F16 else raw.bitcast(F32).cast(F64)
      f_clean = s_f64.ne(s_f64).where(_c(0.0, F64), s_f64)
      lo = _c((0.0, 0.0, 0.0, 0.0, -32768.0, -2147483648.0, 0.0, -128.0)[dt], F64)
      hi = _c((0.0, 0.0, 65535.0, 4294967295.0, 32767.0, 2147483647.0, 255.0, 127.0)[dt], F64)
      f_cl = (f_clean < lo).where(lo, (f_clean > hi).where(hi, f_clean.trunc()))
      out = f_cl.cast(U32) if dt == mesa.TYPE_U32 else f_cl.cast(I64).cast(U32)
    else:
      out = [_c(0, I64), _c(0, I64), (raw & _c(0xFFFF)).cast(I64), raw.cast(I64), si.cast(I64), raw.bitcast(I32).cast(I64),
             sb.cast(I64), sb.cast(I64)][st].cast(U32)
    if dt == mesa.TYPE_U8: out = out & _c(0xFF)
    elif dt == mesa.TYPE_U8_32: out = out.cast(U8).bitcast(I8).cast(U16).cast(U32)
    self.wdst(dst_half, out)

  def mem(self) -> None:
    i = self.i
    assert isinstance(i, (Load, Store))
    is_ld, esz = isinstance(i, Load), 1 if i.type in (mesa.TYPE_U8, mesa.TYPE_U8_32) else 2 if i.type in HALF_TYPES else 4
    half, data = i.type in HALF_TYPES, ("dst",) if isinstance(i, Load) else ("val",)
    lo = self.rreg(("addr",))
    if i.op in (mesa.OPC_LDG, mesa.OPC_STG):
      addr = (lo.cast(U64) | (self.rreg(("addr",), 1).cast(U64) << _c(32, U64))) + self.var(("offset",)).bitcast(I32).cast(I64).bitcast(U64)
      if i.reg_off is not None:
        _, rsh, roff = i.reg_off
        addr = addr + ((self.rreg(("reg_off", 0)).cast(U64) << _c(rsh, U64)) + _c(roff, U64)) * _c(esz, U64)
      buf, ok, base = VMEM, TRUE, addr.cast(I64)
    else:
      off = lo.bitcast(I32) + self.var(("offset",)).bitcast(I32)
      local, pvt_size = i.op in (mesa.OPC_LDL, mesa.OPC_STL), int(self.pvt.shape[0]) // MAX_LOCAL
      ok = (off >= _ci(0)) & (off + _ci(esz * i.size) <= _ci(self.lmem_size if local else pvt_size))
      buf, base = (LMEM, off) if local else (self.pvt, self.lane * _ci(pvt_size) + off)
      # ldp past the private size reads 0 (the closed compiler emits some with a pvtmem 0 header, hardware runs them)
      if not is_ld or local: self.err(_not(ok), f"out of bounds {'local' if local else 'private'} access")
    for comp in range(i.size):
      if is_ld:
        v = _c(0)
        for b in range(esz): v = v | (self.ld(buf, (base + _c(comp * esz + b, base.dtype)).valid(ok & self.act)).cast(U32) << _c(8 * b))
        if i.type == mesa.TYPE_U8_32: v = v.cast(U8).bitcast(I8).cast(U16).cast(U32)
        self.wreg(data, comp, half, v)
      else:
        v = self.hreg(data, comp).cast(U32) if half else self.rreg(data, comp)
        for b in range(esz): self.st(buf, base + _c(comp * esz + b, base.dtype), ((v >> _c(8 * b)) & _c(0xFF)).cast(U8), ok)

  def img(self, meta:UOp, idx:UOp, n:int) -> list[UOp]:
    base = idx.clamp(0, max(n - 1, 0)) * _ci(IMG_META)
    return [self.ld(meta, base + _ci(j)) for j in range(IMG_META)]

  def isam(self) -> None:
    i = self.i
    assert isinstance(i, Cat5)
    t_idx = self.hreg(("src3",)).cast(I32) if i.s2en else self.var(("tex",)).cast(I32)
    oob = (t_idx < _ci(0)) | (t_idx >= _ci(self.n_tex))
    addr, w, h, pitch, f16 = self.img(TEXM, t_idx, self.n_tex)
    tx, ty = self.rreg(("src1",)).cast(U64), self.rreg(("src1",), 1).cast(U64)
    ok, elem, is16, dst_f16 = _not(oob) & (tx < w) & (ty < h), ty * pitch + tx * _c(4, U64), f16.ne(_c(0, U64)), i.type == mesa.TYPE_F16
    vals = []
    for ch in (ch for ch in range(4) if i.wrmask >> ch & 1):
      e = elem + _c(ch, U64)
      fv = is16.where(self.ld(VMEM16, ((addr >> _c(1, U64)) + e).cast(I64).valid(self.act & ok & is16)).bitcast(F16).cast(F32),
                      self.ld(VMEM32, ((addr >> _c(2, U64)) + e).cast(I64).valid(self.act & ok & _not(is16))).bitcast(F32))
      fv = ok.where(fv, _c(0.0, F32))
      vals.append(fv.cast(F16).bitcast(U16).cast(U32) if dst_f16 else fv.bitcast(U32))
    for j, v in enumerate(vals):
      self.wreg(("dst",), j, dst_f16, oob.where(self.hreg(("dst",), j).cast(U32) if dst_f16 else self.rreg(("dst",), j), v))
    self.err(oob, "texture is not bound")

  def stib(self) -> None:
    i = self.i
    assert isinstance(i, Ibo)
    if i.ssbo >= self.n_ibo: return self.err(TRUE, "IBO is not bound")
    addr, w, h, pitch, f16 = self.img(IBOM, self.var(("ssbo",)).cast(I32), self.n_ibo)
    ix, iy = self.rreg(("coord",)).cast(U64), self.rreg(("coord",), 1).cast(U64)
    ok, is16 = (ix < w) & (iy < h), f16.ne(_c(0, U64))
    for comp in range(i.ncomp):
      vf = self.hreg(("val",), comp).bitcast(F16).cast(F32) if i.type == mesa.TYPE_F16 else self.rreg(("val",), comp).bitcast(F32)
      e = iy * pitch + ix * _c(4, U64) + _c(comp, U64)
      self.st(VMEM16, ((addr >> _c(1, U64)) + e).cast(I64), vf.cast(F16).bitcast(U16), ok & is16)
      self.st(VMEM32, ((addr >> _c(2, U64)) + e).cast(I64), vf.bitcast(U32), ok & _not(is16))

  def call(self) -> None:
    base = self.lane * _ci(MAX_CALLS + 1)
    depth = self.ld(CALLS, base)
    ovf = depth >= _ci(MAX_CALLS)
    self.err(ovf, "call stack overflow")
    self.st(CALLS, base + depth + _ci(1), self.var(("pc",), 1).cast(I32), _not(ovf))
    self.st(CALLS, base, ovf.where(depth, depth + _ci(1)))

  def ret(self) -> None:
    base = self.lane * _ci(MAX_CALLS + 1)
    depth = self.ld(CALLS, base)
    self.err(depth <= _ci(0), "ret without call")
    self.st(CALLS, base, (depth - _ci(1)).maximum(_ci(0)))

  def compile(self, k:int) -> UOp:
    """Iteration k of a (rpt) instruction, or all of any other instruction."""
    i, self.k = self.i, k
    self.lanes()
    if isinstance(i, Cat5): self.isam()
    elif isinstance(i, Ibo): self.stib()
    elif isinstance(i, Cat0) and i.op == mesa.OPC_CALL: self.call()
    elif isinstance(i, Cat0) and i.op == mesa.OPC_RET: self.ret()
    elif isinstance(i, (Cat2, Cat3)): self.alu(k)
    elif isinstance(i, Cat4): self.sfu(k)
    elif isinstance(i, Cat1): self.mov(k)
    elif isinstance(i, (Load, Store)): self.mem()
    elif not isinstance(i, (Cat0, Cat7)): raise i.error()
    return UOp.sink(UOp.group(*self.stores).end(self.lane)) if self.stores else UOp.sink()

SEM_ATTRS = ("op", "dst_half", "sat", "cond", "src_type", "dst_type", "round", "type", "size", "wrmask", "s2en", "ncomp")
REG_ATTRS = {Cat1: ("dst", "dst2"), Cat2: ("dst",), Cat3: ("dst",), Cat4: ("dst",), Cat5: ("dst", "src1", "src3"), Load: ("dst", "addr"),
             Store: ("val", "addr"), Ibo: ("val", "coord")}
ITERATED = (Cat1, Cat2, Cat3, Cat4)

def _sem_key(i:Inst, k:int, merged:bool, demote:bool, pvt_size:int, lmem_size:int, n_tex:int, n_ibo:int) -> tuple:
  """Everything the lowering of iteration k decides on. Registers and immediates only matter for being past a0, the rest are variables."""
  span = [k] if isinstance(i, ITERATED) else range(max(i.size if isinstance(i, (Load, Store)) else 1, 4))
  regs = next((a for c, a in REG_ATTRS.items() if isinstance(i, c)), ())
  ctx = pvt_size if i.op in (mesa.OPC_LDP, mesa.OPC_STP) else lmem_size if i.op in (mesa.OPC_LDL, mesa.OPC_STL) else \
        n_tex if isinstance(i, Cat5) else i.ssbo >= n_ibo if isinstance(i, Ibo) else None
  return (type(i).__name__, tuple(getattr(i, a, None) for a in SEM_ATTRS), merged, demote, ctx,
          tuple((s.kind, s.half, s.absneg, s.r, tuple(s.val + (j if s.r else 0) >= A0 for j in span) if s.kind == "r" else None)
                for s in getattr(i, "srcs", ())),
          tuple(tuple(getattr(i, a) + j >= A0 for j in span) if hasattr(i, a) else None for a in regs),
          None if not isinstance(i, (Load, Store)) or i.reg_off is None else (i.reg_off[0] >= A0, *i.reg_off[1:]))

instruction_cache:dict[tuple, tuple[UOp, dict[UOp, tuple[Path, int, bool]]]] = {}

def _bind(call:UOp, dyn:dict[UOp, tuple[Path, int, bool]], i:Inst|None, k:int, ctx:dict[str, int]) -> UOp:
  def value(path:Path, add:int, it:bool) -> int:
    base = ctx[path[0]] if isinstance(path[0], str) and path[0].startswith("$") else _resolve(unwrap(i), path)
    return (base + add + (k if it else 0)) & 0xFFFFFFFF
  vals = {p: value(*d) for p, d in dyn.items()}
  return call.replace(src=(call.body, *(_c(vals[b]) if b in vals else b for b in call.src_without_body)))

def instruction_calls(i:Inst, merged:bool, demote:bool, pvt:UOp, lmem_size:int, n_tex:int, n_ibo:int, ctx:dict[str, int]) -> list[UOp]:
  """The lowered CALLs of an instruction, one per (rpt) iteration, with instance values bound as constants. Equal semantics lower once."""
  calls = []
  for k in range(i.iterations) if isinstance(i, ITERATED) else [0]:
    key = _sem_key(i, k, merged, demote, int(pvt.shape[0]), lmem_size, n_tex, n_ibo)
    def lower() -> tuple[UOp, dict[UOp, tuple[Path, int, bool]]]:
      li = _Lift(i, merged, demote, pvt, lmem_size, n_tex, n_ibo)
      # the name is part of tinygrad's program cache key, so it must be the same for every equal body
      name = f"qcom_{mesa.opc_t.get(i.op, i.op)}_{hashlib.sha256(repr(key).encode()).hexdigest()[:12]}"
      return emit_instruction(li.compile(k).replace(arg=KernelInfo(name))), li.dyn
    if (cached:=instruction_cache.get(key)) is None: cached = instruction_cache[key] = lower()
    elif QCOM_LIFT_CHECK:
      body, dyn = lower()
      assert body is cached[0] and dyn == cached[1], f"pc {i.pc}: {i.word:#x} shares a body that lowers differently"
    calls.append(_bind(*cached, i, k, ctx))
  return calls

branch_cache:dict[tuple, tuple[UOp, dict[UOp, tuple[Path, int, bool]]]] = {}

def branch_call(last:Inst, kind:str, ctx:dict[str, int]) -> UOp:
  """Moves the block's lanes to their next block: kind is end, ret, jump (to $taken) or cond (to $taken or $fall)."""
  key = (kind, last.op, getattr(last, "comp1", 0), getattr(last, "inv1", 0), getattr(last, "comp2", 0), getattr(last, "inv2", 0)) \
        if kind == "cond" else (kind,)
  if (cached:=branch_cache.get(key)) is None:
    li = _Lift(last, False, False, UOp.param(-1, U8, MAX_LOCAL, name="pvt"), 0, 0, 0)
    li.lanes()
    if kind == "ret":
      base = li.lane * _ci(MAX_CALLS + 1)
      target = CALLS.index(base + CALLS.index(base).load() + _ci(1)).load()
    elif kind == "cond":
      assert isinstance(last, Cat0)
      def p(comp:int) -> UOp: return R.index(li.ridx(_ci(P0 + comp))).load().ne(_c(0))
      if last.op == mesa.OPC_PREDT: cond = _not(p(0))
      elif last.op == mesa.OPC_PREDF: cond = p(0)
      elif last.op == mesa.OPC_BR: cond = p(last.comp1) ^ _cb(bool(last.inv1))
      else:
        b1, b2 = p(last.comp1) ^ _cb(bool(last.inv1)), p(last.comp2) ^ _cb(bool(last.inv2))
        cond = (b1 | b2) if last.op == mesa.OPC_BRAO else (b1 & b2)
      target = cond.where(li.var(("$taken",)).cast(I32), li.var(("$fall",)).cast(I32))
    else: target = li.var(("$taken",)).cast(I32) if kind == "jump" else _ci(-1)
    # after an error every lane exits, so a bad ret or a loop on garbage values can't spin forever
    li.st(PCS, li.lane, ERR.index(_ci(0)).load().eq(_ci(0)).where(target, _ci(-1)))
    name = f"qcom_branch_{hashlib.sha256(repr(key).encode()).hexdigest()[:12]}"
    cached = branch_cache[key] = (emit_instruction(UOp.sink(UOp.group(*li.stores).end(li.lane)).replace(arg=KernelInfo(name))), li.dyn)
  return _bind(*cached, None, 0, ctx)

@functools.cache
def _set_bpc() -> tuple[UOp, UOp]:
  v = UOp.variable("v0", 0, 0xFFFFFFFF, U32)
  return emit_instruction(UOp.sink(LCTX.index(_ci(1)).store(v.cast(I32))).replace(arg=KernelInfo("qcom_set_bpc"))), v
def set_bpc(pc:int) -> UOp:
  call, v = _set_bpc()
  return call.replace(src=(call.body, *(_c(pc) if b is v else b for b in call.src_without_body)))

def wave_block(instructions:list[UOp]) -> UOp:
  """emit_block's basic block without its per-wave loop: the lanes gate themselves, so the wave wrapper would be one more function to compile."""
  bufs = dedup([b for call in instructions for b in call.src_without_body if b.op is Ops.PARAM or b.addrspace is AddrSpace.ALU])
  params = {b: UOp.param(j, b.dtype, b.shape, addrspace=b.addrspace) for j, b in enumerate(bufs)}
  linear = [*params.values(), *(call.replace(src=(call.body, *(params[b] for b in call.src_without_body))) for call in instructions)]
  # named by content: tinygrad numbers same-named bodies per program and the number is part of its compile cache key
  name = f"emu_block_{UOp.sink(*linear).key.hex()[:12]}"
  return UOp(Ops.PROGRAM, src=(sink:=UOp.sink(*linear, arg=KernelInfo(name)), UOp(Ops.LINEAR, src=(*linear, sink)))).call(*bufs)

def _ends_block(i:Inst) -> bool:
  return (isinstance(i, Cat0) and (i.op in BRANCHES or i.op in (mesa.OPC_END, mesa.OPC_CALL, mesa.OPC_RET))) or \
         (isinstance(i, Cat7) and i.op == mesa.OPC_BAR)

def lift(d:Dispatch) -> UOp:
  prog = [decode_inst(pc, w) for pc, w in enumerate(memoryview(d.image).cast("Q").tolist())]
  # predt/predf jump to the prede that ends their block, or past the predf in a predt, predf, prede block
  preds = [i for i in prog if isinstance(i, Cat0) and i.op in (mesa.OPC_PREDT, mesa.OPC_PREDF, mesa.OPC_PREDE)]
  pad:list[Cat0|None] = [*preds, None, None]
  for i, nxt, after in zip(preds, pad[1:], pad[2:]):
    if i.op == mesa.OPC_PREDE or nxt is None: continue
    if nxt.op == mesa.OPC_PREDE: i.target = nxt.pc
    elif nxt.op != i.op and after is not None and after.op == mesa.OPC_PREDE: i.target = nxt.pc + 1
  jumps = {i.target for i in prog if isinstance(i, Cat0) and i.op in BRANCHES | {mesa.OPC_CALL}}
  leaders = {d.entry} | jumps | {i.pc + 1 for i in prog if _ends_block(i)}
  ret_sites = {i.pc + 1: UNCOND for i in prog if isinstance(i, Cat0) and i.op == mesa.OPC_CALL and i.pc + 1 < len(prog)}
  starts = sorted(pc for pc in leaders if pc < len(prog))
  blocks:dict[int, list[int]] = {}
  paths:dict[int, dict[int, int]] = {}
  for n, start in enumerate(starts):
    end = starts[n + 1] if n + 1 < len(starts) else len(prog)
    blocks[start] = list(range(start, end))
    last, fall = prog[end - 1], end
    if isinstance(last, Cat0) and last.op == mesa.OPC_END: paths[start] = {}
    elif isinstance(last, Cat0) and last.op in (mesa.OPC_JUMP, mesa.OPC_CALL): paths[start] = {last.target: UNCOND}
    elif isinstance(last, Cat0) and last.op == mesa.OPC_RET: paths[start] = dict(ret_sites)
    elif isinstance(last, Cat0) and last.op in BRANCHES:
      paths[start] = {last.target: UNCOND} if last.target == fall else {last.target: COND_TAKEN, fall: COND_NOT_TAKEN}
    else: paths[start] = {fall: UNCOND} if fall < len(prog) else {}
  regions = cfg_regions(paths, d.entry)

  n = math.prod(d.local_size)
  pvt = UOp.param(-1, U8, max(d.pvt_size, 1) * MAX_LOCAL, name="pvt")
  # its own slot, so the lifter's post pass (which numbers allocs and drops NATIVE, neither of which the bodies have) isn't needed
  active, axes = UOp.alloc((1,), dtypes.bool, 0, AddrSpace.REG), itertools.count(10)

  block_calls:dict[int, list[UOp]] = {}
  for block_pc, pcs in blocks.items():
    last, dsts = prog[pcs[-1]], {kind: dst for dst, kind in paths[block_pc].items()}
    ctx = {"$n": n, "$bpc": block_pc, "$taken": dsts.get(COND_TAKEN, dsts.get(UNCOND, -1)), "$fall": dsts.get(COND_NOT_TAKEN, -1)}
    # a call without buffer arguments (end, nop, prede) does nothing
    instructions = [c for pc in pcs for c in instruction_calls(prog[pc], d.merged, d.demote, pvt, d.lmem_size, len(d.textures), len(d.ibos), ctx)
                    if any(b.addrspace is not AddrSpace.ALU for b in c.src_without_body)]
    kind = "ret" if isinstance(last, Cat0) and last.op == mesa.OPC_RET else "cond" if len(dsts) == 2 else "jump" if dsts else "end"
    instructions.append(branch_call(last, kind, ctx))
    block_calls[block_pc] = [set_bpc(block_pc), *instructions]

  gx, gy, _ = d.groups
  lx, ly, _ = d.local_size
  wg = UOp.range(math.prod(d.groups), 0, dtype=dtypes.int)
  t = UOp.range(n, 1, dtype=dtypes.int)
  ids = [(d.localid_reg, [t % lx, (t // lx) % ly, t // (lx * ly)]), (d.wgid_reg, [wg % gx, (wg // gx) % gy, wg // (gx * gy)])]
  init = [R.after(wg).index((reg + j) * n + t).store(v.cast(U32)) for reg, vs in ids if reg != INVALID_REG for j, v in enumerate(vs)]
  initialized = PCS.after(*init, wg).index(t).store(d.entry).end(t)

  def emit_dispatch(regions:list[CFGRegion], scopes:tuple[UOp, ...], end:UOp) -> UOp:
    # every call is masked by its block's pc, so consecutive blocks at one loop level share a function: a lane that one block's branch moves
    # to a later block runs there in the same pass, the order the blocks run in anyway. A function costs a compile, its size barely does.
    run:list[UOp] = []
    def flush(end:UOp) -> UOp:
      if not run: return end
      call = wave_block(run.copy())
      run.clear()
      return call.replace(src=(call.body, *(b if b.addrspace is AddrSpace.ALU else b.after(end, *scopes) for b in call.src_without_body)))
    for pc, body in regions:
      if body:
        end = flush(end)
        loop = UOp.loop(next(axes), end)
        end = emit_dispatch(body, scopes + (loop,), loop)
        # the loop repeats while any lane is back at its header
        check = emu_loop_active(PCS.after(end, *scopes, loop), active, _c(pc, dtypes.int), _c(n, dtypes.int))
        end = end.backedge(loop, active.after(check, *scopes, loop)[0].load())
      else: run.extend(block_calls[pc])
    return flush(end)
  ret = emit_dispatch(regions, (wg,), initialized).end(wg).sink(VMEM, arg=KernelInfo(name="qcom_emu"))
  state, nodes = (VMEM, VMEM16, VMEM32, CONSTS, LMEM, ERR, TEXM, IBOM, R, H, pvt, CALLS, PCS, LCTX), set(ret.toposort())
  return ret.substitute({b: UOp.param(j, b.dtype, b.shape, name=b.arg.name, addrspace=b.addrspace)
                         for j, b in enumerate(b for b in state if b in nodes)})

@functools.cache
def _src_hash() -> str: return hashlib.sha256(b"".join(pathlib.Path(__file__).with_name(f).read_bytes() for f in ("emu.py", "lift.py"))).hexdigest()

dispatch_cache:dict[tuple, tuple[Callable, tuple[str, ...]]] = {}

def program(key:tuple, d:Dispatch) -> tuple[Callable, tuple[str, ...]]:
  """Lift, compile and disk-cache one dispatch shape, so each kernel compiles once per machine instead of once per process."""
  if key in dispatch_cache: return dispatch_cache[key]
  dkey = hashlib.sha256(repr((_src_hash(), key)).encode()).hexdigest()
  if (cached:=diskcache_get("qcom_lift", dkey)) is None:
    with Context(DEV=DEV.target("CPU", renderer="LLVM"), NOOPT=1, CHECK_OOB=0, EMULATED_DTYPES="", TRANSCENDENTAL=1, CAPTURE_PROCESS_REPLAY=0):
      prg = to_program(lift(d), Device["CPU"].renderer)
    memo:dict[bytes, tuple] = {}
    def tree(p:UOp) -> tuple:
      # every block and instruction body is its own linked function, an equal body is shared
      if p.key not in memo:
        sig = tuple((q.arg.name, q.arg.addrspace, q.dtype, q._shape) for q in p.kernel_params)
        links = {c.body.src[0].arg.function_name: tree(c.body) for c in p.src[1].src if c.op is Ops.CALL and c.body.op is Ops.PROGRAM}
        memo[p.key] = (TinyELF(p.src[3].arg, p.src[0].arg.function_name, p.arg.target, sig), links)
      return memo[p.key]
    diskcache_put("qcom_lift", dkey, cached:=(tree(prg), tuple(q.arg.name for q in prg.kernel_params)))
  loaded:dict[int, Any] = {}
  def load(t:tuple) -> Any:
    if id(t) not in loaded: loaded[id(t)] = Device["CPU"].runtime(t[0], links={k: load(v) for k, v in t[1].items()})
    return loaded[id(t)]
  dispatch_cache[key] = ret = (load(cached[0]), cached[1])
  return ret

def run(d:Dispatch):
  n = math.prod(d.local_size)
  fn, names = program((d.image, d.local_size, d.groups, d.localid_reg, d.wgid_reg, d.pvt_size, d.demote, d.entry, d.merged, d.lmem_size,
                       len(d.textures), len(d.ibos)), d)
  err = array.array("i", [0, 0])
  arrs = {"consts": d.consts, "texm": _pack_images(d.textures), "ibom": _pack_images(d.ibos), "pcs": array.array("i", bytes(4 * n)),
          "lctx": array.array("i", [n, 0]), "calls": array.array("i", bytes(4 * (MAX_CALLS + 1) * n)),
          "lmem": array.array("B", bytes(1 << 16)), "err": err,
          "r": array.array("I", [REG_INIT]) * (n * NREGS), "h": array.array("H", [REG_INIT & 0xFFFF]) * (n * NREGS),
          "pvt": array.array("B", bytes(max(d.pvt_size, 1) * n))}
  fn(*[arrs[nm].buffer_info()[0] if nm in arrs else 0 for nm in names])
  code, epc = err
  if code: raise RuntimeError(f"pc {epc}: {ERRS[code]}")
