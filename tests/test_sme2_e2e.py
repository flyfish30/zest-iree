#!/usr/bin/env python3
"""End-to-end checks of the SME2 ukernel path on common matmul patterns.

Each case is compiled with and without the SME2 ukernels and the outputs are
compared. Usage:
  tests/test_sme2_e2e.py [--tools DIR] [--ukernels LIST] [--keep DIR] [case...]
"""
import argparse, glob, os, random, re, shutil, struct, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser()
ap.add_argument("--tools", default=os.path.join(ROOT, "..", "iree-build", "tools"))
ap.add_argument("--ukernels", default="inner_tiled")
ap.add_argument("--shape", default="200,230,256")
ap.add_argument("--keep")
ap.add_argument("cases", nargs="*")
ARGS = ap.parse_args()
T = ARGS.tools
D = ARGS.keep or tempfile.mkdtemp(prefix="sme2_e2e_")
os.makedirs(D, exist_ok=True)
BASE = ["--iree-hal-target-device=local", "--iree-hal-local-target-device-backends=llvm-cpu", "--iree-llvmcpu-target-cpu=apple-m4"]
SME = ["--iree-opt-data-tiling", "--iree-llvmcpu-enable-inner-tiled", f"--iree-llvmcpu-enable-llvm-ukernels={ARGS.ukernels}"]

def ty(s, e="f32"): return "tensor<" + "x".join(map(str, s)) + "x" + e + ">"

class G:
    def __init__(s): s.args=[]; s.body=[]; s.n=0
    def v(s): s.n+=1; return f"%v{s.n}"
    def arg(s, shape, e="f32"):
        a=f"%a{len(s.args)}"; s.args.append((a, shape, e)); return (a, shape, e)
    def emit(s, txt): s.body.append(txt)
    def empty(s, shape, e="f32"):
        v=s.v(); s.emit(f"{v} = tensor.empty() : {ty(shape,e)}"); return v
    def zero(s, shape, e="f32"):
        em=s.empty(shape,e); z=s.v(); f=s.v()
        s.emit(f"{z} = arith.constant {'0' if e.startswith('i') else '0.0'} : {e}")
        s.emit(f"{f} = linalg.fill ins({z} : {e}) outs({em} : {ty(shape,e)}) -> {ty(shape,e)}")
        return (f, shape, e)
    def mm(s, a, b, out=None, tb=False, e=None, acc=None):
        m=a[1][0]; n=b[1][0] if tb else b[1][1]
        c=acc or s.zero([m,n], e or a[2]); r=s.v()
        maps=' indexing_maps = [affine_map<(m, n, k) -> (m, k)>, affine_map<(m, n, k) -> (n, k)>, affine_map<(m, n, k) -> (m, n)>]' if tb else ''
        s.emit(f"{r} = linalg.matmul{maps} ins({a[0]}, {b[0]} : {ty(*a[1:])}, {ty(*b[1:])}) outs({c[0]} : {ty(*c[1:])}) -> {ty(*c[1:])}")
        return (r, c[1], c[2])
    def gen(s, ins, maps, shape, body, e="f32", red=()):
        o=s.empty(shape,e); r=s.v(); rank=len(maps[0].split("->")[0].strip("() ").split(","))
        it=", ".join('"reduction"' if i in red else '"parallel"' for i in range(rank))
        ml=", ".join(f"affine_map<{m}>" for m in maps)
        bargs=", ".join(f"%i{i}: {x[2]}" for i,x in enumerate(ins))
        s.emit(f"{r} = linalg.generic {{indexing_maps = [{ml}], iterator_types = [{it}]}} ins({', '.join(x[0] for x in ins)} : {', '.join(ty(*x[1:]) for x in ins)}) outs({o} : {ty(shape,e)}) {{ ^bb0({bargs}, %o: {e}): {body} }} -> {ty(shape,e)}")
        return (r, shape, e)
    def text(s, outs):
        sig=", ".join(f"{a}: {ty(sh,e)}" for a,sh,e in s.args)
        ot=", ".join(ty(*o[1:]) for o in outs)
        return f"module {{\nfunc.func @f({sig}) -> ({ot}) {{\n" + "\n".join(s.body) + f"\nreturn {', '.join(o[0] for o in outs)} : {ot}\n}}\n}}\n"

M2="(d0, d1) -> (d0, d1)"; M1="(d0, d1) -> (d1)"
cases={}
def case(f): cases[f.__name__]=f; return f
M,N,K=map(int, ARGS.shape.split(","))

@case
def linear_nt(g): return [g.mm(g.arg([M,K]), g.arg([N,K]), tb=True)]
@case
def bias(g):
    r=g.mm(g.arg([M,K]), g.arg([N,K]), tb=True); b=g.arg([N])
    return [g.gen([r,b],[M2,M1,M2],[M,N],"%s = arith.addf %i0, %i1 : f32 linalg.yield %s : f32")]
@case
def residual(g):
    r=g.mm(g.arg([M,K]), g.arg([N,K]), tb=True); b=g.arg([M,N])
    return [g.gen([r,b],[M2,M2,M2],[M,N],"%s = arith.addf %i0, %i1 : f32 linalg.yield %s : f32")]
@case
def scale_vec(g):
    r=g.mm(g.arg([M,K]), g.arg([N,K]), tb=True); b=g.arg([N])
    return [g.gen([r,b],[M2,M1,M2],[M,N],"%s = arith.mulf %i0, %i1 : f32 linalg.yield %s : f32")]
@case
def swiglu(g):
    x=g.arg([M,K]); a=g.mm(x, g.arg([N,K]), tb=True); b=g.mm(x, g.arg([N,K]), tb=True)
    return [g.gen([a,b],[M2,M2,M2],[M,N],"%ng = arith.negf %i0 : f32 %ex = math.exp %ng : f32 %one = arith.constant 1.0 : f32 %d = arith.addf %ex, %one : f32 %si = arith.divf %i0, %d : f32 %s = arith.mulf %si, %i1 : f32 linalg.yield %s : f32")]
@case
def relu(g):
    r=g.mm(g.arg([M,K]), g.arg([N,K]), tb=True)
    return [g.gen([r],[M2,M2],[M,N],"%z = arith.constant 0.0 : f32 %s = arith.maximumf %i0, %z : f32 linalg.yield %s : f32")]
@case
def mlp_chain(g):
    r=g.mm(g.arg([M,K]), g.arg([N,K]), tb=True)
    h=g.gen([r],[M2,M2],[M,N],"%z = arith.constant 0.0 : f32 %s = arith.maximumf %i0, %z : f32 linalg.yield %s : f32")
    return [g.mm(h, g.arg([K,N]), tb=True)]
@case
def decode_m1(g): return [g.mm(g.arg([1,K]), g.arg([N,K]), tb=True)]
@case
def matvec(g):
    w=g.arg([N,K]); x=g.arg([K]); c=g.zero([N]); r=g.v()
    g.emit(f"{r} = linalg.matvec ins({w[0]}, {x[0]} : {ty([N,K])}, {ty([K])}) outs({c[0]} : {ty([N])}) -> {ty([N])}")
    return [(r,[N],"f32")]
@case
def bmm(g):
    a=g.arg([2,40,48]); b=g.arg([2,48,50]); c=g.zero([2,40,50]); r=g.v()
    g.emit(f"{r} = linalg.batch_matmul ins({a[0]}, {b[0]} : {ty(a[1])}, {ty(b[1])}) outs({c[0]} : {ty(c[1])}) -> {ty(c[1])}")
    return [(r,c[1],"f32")]
@case
def bmm_nt(g):
    a=g.arg([2,40,48]); b=g.arg([2,50,48]); c=g.zero([2,40,50]); r=g.v()
    g.emit(f"{r} = linalg.batch_matmul indexing_maps = [affine_map<(b,m,n,k)->(b,m,k)>, affine_map<(b,m,n,k)->(b,n,k)>, affine_map<(b,m,n,k)->(b,m,n)>] ins({a[0]}, {b[0]} : {ty(a[1])}, {ty(b[1])}) outs({c[0]} : {ty(c[1])}) -> {ty(c[1])}")
    return [(r,c[1],"f32")]
@case
def bcast_batch(g):
    a=g.arg([2,M,K]); b=g.arg([N,K]); c=g.zero([2,M,N]); r=g.v()
    g.emit(f"{r} = linalg.generic {{indexing_maps = [affine_map<(b,m,n,k)->(b,m,k)>, affine_map<(b,m,n,k)->(n,k)>, affine_map<(b,m,n,k)->(b,m,n)>], iterator_types=[\"parallel\",\"parallel\",\"parallel\",\"reduction\"]}} ins({a[0]}, {b[0]} : {ty(a[1])}, {ty(b[1])}) outs({c[0]} : {ty(c[1])}) {{ ^bb0(%x: f32, %y: f32, %z: f32): %p = arith.mulf %x, %y : f32 %q = arith.addf %z, %p : f32 linalg.yield %q : f32 }} -> {ty(c[1])}")
    return [(r,c[1],"f32")]
@case
def reshape3d(g):
    a=g.arg([2,M,K]); c=g.v()
    g.emit(f"{c} = tensor.collapse_shape {a[0]} [[0, 1], [2]] : {ty(a[1])} into {ty([2*M,K])}")
    r=g.mm((c,[2*M,K],"f32"), g.arg([N,K]), tb=True); e=g.v()
    g.emit(f"{e} = tensor.expand_shape {r[0]} [[0, 1], [2]] output_shape [2, {M}, {N}] : {ty([2*M,N])} into {ty([2,M,N])}")
    return [(e,[2,M,N],"f32")]
@case
def softmax_after(g):
    r=g.mm(g.arg([M,K]), g.arg([N,K]), tb=True); o=g.empty([M,N]); s=g.v()
    g.emit(f"{s} = linalg.softmax dimension(1) ins({r[0]} : {ty([M,N])}) outs({o} : {ty([M,N])}) -> {ty([M,N])}")
    return [(s,[M,N],"f32")]
@case
def transpose_after(g):
    r=g.mm(g.arg([M,K]), g.arg([N,K]), tb=True)
    return [g.gen([r],[M2,"(d0, d1) -> (d1, d0)"],[N,M],"linalg.yield %i0 : f32")]
@case
def slice_k(g):
    # In-dispatch pack producers keep whole panels on the stack.
    K=min(globals()["K"],64)
    a=g.arg([M,K+32]); b=g.arg([N,K+32]); x=g.v(); y=g.v()
    g.emit(f"{x} = tensor.extract_slice {a[0]}[0, 16] [{M}, {K}] [1, 1] : {ty(a[1])} to {ty([M,K])}")
    g.emit(f"{y} = tensor.extract_slice {b[0]}[0, 16] [{N}, {K}] [1, 1] : {ty(b[1])} to {ty([N,K])}")
    return [g.mm((x,[M,K],"f32"),(y,[N,K],"f32"),tb=True)]
@case
def insert_out(g):
    r=g.mm(g.arg([M,K]), g.arg([N,K]), tb=True); d=g.arg([M+20,N+40]); o=g.v()
    g.emit(f"{o} = tensor.insert_slice {r[0]} into {d[0]}[10, 20] [{M}, {N}] [1, 1] : {ty([M,N])} into {ty([M+20,N+40])}")
    return [(o,[M+20,N+40],"f32")]
@case
def lhs_t(g):
    a=g.arg([K,M]); b=g.arg([K,N]); c=g.zero([M,N]); r=g.v()
    g.emit(f"{r} = linalg.matmul indexing_maps = [affine_map<(m,n,k)->(k,m)>, affine_map<(m,n,k)->(k,n)>, affine_map<(m,n,k)->(m,n)>] ins({a[0]}, {b[0]} : {ty(a[1])}, {ty(b[1])}) outs({c[0]} : {ty(c[1])}) -> {ty(c[1])}")
    return [(r,c[1],"f32")]
@case
def f16_f32(g): return [g.mm(g.arg([40,48],"f16"), g.arg([50,48],"f16"), tb=True, e="f32")]
@case
def bf16_f32(g): return [g.mm(g.arg([40,48],"bf16"), g.arg([50,48],"bf16"), tb=True, e="f32")]
@case
def i8_i32(g): return [g.mm(g.arg([40,48],"i8"), g.arg([50,48],"i8"), tb=True, e="i32")]
@case
def out_f16(g):
    r=g.mm(g.arg([M,K]), g.arg([N,K]), tb=True)
    return [g.gen([r],[M2,M2],[M,N],"%s = arith.truncf %i0 : f32 to f16 linalg.yield %s : f16", e="f16")]
@case
def dequant(g):
    a=g.arg([M,K]); w=g.arg([N,K],"i8")
    d=g.gen([w],[M2,M2],[N,K],"%c = arith.sitofp %i0 : i8 to f32 %k = arith.constant 0.01 : f32 %s = arith.mulf %c, %k : f32 linalg.yield %s : f32")
    return [g.mm(a,d,tb=True)]
@case
def splitk(g): return [g.mm(g.arg([64,4096]), g.arg([64,4096]), tb=True)]
@case
def multi_out(g):
    r=g.mm(g.arg([M,K]), g.arg([N,K]), tb=True)
    h=g.gen([r],[M2,M2],[M,N],"%s = arith.negf %i0 : f32 linalg.yield %s : f32")
    return [r,h]

def ew(g, r, body): return g.gen([r],[M2,M2],r[1],body)
@case
def accum(g): return [g.mm(g.arg([M,K]), g.arg([N,K]), tb=True, acc=g.arg([M,N]))]
@case
def accum_relu(g):
    r=g.mm(g.arg([M,K]), g.arg([N,K]), tb=True, acc=g.arg([M,N]))
    return [ew(g,r,"%z = arith.constant 0.0 : f32 %s = arith.maximumf %i0, %z : f32 linalg.yield %s : f32")]
@case
def relu_maxnum(g):
    r=g.mm(g.arg([M,K]), g.arg([K,N]))
    return [ew(g,r,"%z = arith.constant 0.0 : f32 %s = arith.maxnumf %z, %i0 : f32 linalg.yield %s : f32")]
@case
def relu_select(g):
    r=g.mm(g.arg([M,K]), g.arg([K,N]))
    return [ew(g,r,"%z = arith.constant 0.0 : f32 %c = arith.cmpf ugt, %i0, %z : f32 %s = arith.select %c, %i0, %z : f32 linalg.yield %s : f32")]
@case
def relu_select_lt(g):
    r=g.mm(g.arg([M,K]), g.arg([K,N]))
    return [ew(g,r,"%z = arith.constant 0.0 : f32 %c = arith.cmpf olt, %i0, %z : f32 %s = arith.select %c, %z, %i0 : f32 linalg.yield %s : f32")]
@case
def not_relu_min(g):
    r=g.mm(g.arg([M,K]), g.arg([K,N]))
    return [ew(g,r,"%z = arith.constant 0.0 : f32 %s = arith.minimumf %i0, %z : f32 linalg.yield %s : f32")]
@case
def not_relu_inv(g):
    r=g.mm(g.arg([M,K]), g.arg([K,N]))
    return [ew(g,r,"%z = arith.constant 0.0 : f32 %c = arith.cmpf olt, %i0, %z : f32 %s = arith.select %c, %i0, %z : f32 linalg.yield %s : f32")]
@case
def relu_multiuse(g):
    r=g.mm(g.arg([M,K]), g.arg([K,N]))
    return [r, ew(g,r,"%z = arith.constant 0.0 : f32 %s = arith.maximumf %i0, %z : f32 linalg.yield %s : f32")]
@case
def bias_relu(g):
    r=g.mm(g.arg([M,K]), g.arg([N,K]), tb=True); b=g.arg([N])
    return [g.gen([r,b],[M2,M1,M2],[M,N],"%a = arith.addf %i0, %i1 : f32 %z = arith.constant 0.0 : f32 %s = arith.maximumf %a, %z : f32 linalg.yield %s : f32")]
@case
def out_t(g):
    a=g.arg([M,K]); b=g.arg([K,N]); c=g.zero([N,M]); r=g.v()
    g.emit(f"{r} = linalg.matmul indexing_maps = [affine_map<(m,n,k)->(m,k)>, affine_map<(m,n,k)->(k,n)>, affine_map<(m,n,k)->(n,m)>] ins({a[0]}, {b[0]} : {ty(a[1])}, {ty(b[1])}) outs({c[0]} : {ty(c[1])}) -> {ty(c[1])}")
    return [(r,c[1],"f32")]
@case
def transformer_block(g):
    # Pre-norm attention + ReLU MLP, the shape of one encoder layer.
    S, H, F = 48, 64, 160
    def norm(x):
        c=g.zero([S]); r=g.v()
        g.emit(f"{r} = linalg.generic {{indexing_maps = [affine_map<(i,j)->(i,j)>, affine_map<(i,j)->(i)>], iterator_types=[\"parallel\",\"reduction\"]}} ins({x[0]} : {ty([S,H])}) outs({c[0]} : {ty([S])}) {{ ^bb0(%a: f32, %b: f32): %q = arith.mulf %a, %a : f32 %s = arith.addf %q, %b : f32 linalg.yield %s : f32 }} -> {ty([S])}")
        return g.gen([x,(r,[S],"f32"),g.arg([H])],[M2,"(d0, d1) -> (d0)",M1,M2],[S,H],f"%n = arith.constant {float(H)} : f32 %e = arith.constant 1.0e-5 : f32 %m = arith.divf %i1, %n : f32 %m2 = arith.addf %m, %e : f32 %d = math.sqrt %m2 : f32 %y = arith.divf %i0, %d : f32 %s = arith.mulf %y, %i2 : f32 linalg.yield %s : f32")
    def add(a,b): return g.gen([a,b],[M2,M2,M2],a[1],"%s = arith.addf %i0, %i1 : f32 linalg.yield %s : f32")
    x=g.arg([S,H]); h=norm(x)
    q,k,v=[g.mm(h,g.arg([H,H]),tb=True) for _ in range(3)]
    att=g.mm(q,k,tb=True); o=g.empty([S,S]); p=g.v()
    g.emit(f"{p} = linalg.softmax dimension(1) ins({att[0]} : {ty([S,S])}) outs({o} : {ty([S,S])}) -> {ty([S,S])}")
    x=add(x,g.mm(g.mm((p,[S,S],"f32"),v),g.arg([H,H]),tb=True))
    h=g.mm(norm(x),g.arg([F,H]),tb=True)
    h=ew(g,h,"%z = arith.constant 0.0 : f32 %s = arith.maximumf %i0, %z : f32 linalg.yield %s : f32")
    return [add(x,g.mm(h,g.arg([H,F]),tb=True))]
FUSED = {"transformer_block","relu","mlp_chain","accum_relu","relu_maxnum","relu_select","relu_select_lt"}

def enc(vals,e):
    if e=="f32": return struct.pack(f"<{len(vals)}f",*vals)
    if e=="f16": return struct.pack(f"<{len(vals)}e",*vals)
    if e=="bf16": return b"".join(struct.pack("<f",v)[2:] for v in vals)
    if e=="i8": return struct.pack(f"<{len(vals)}b",*[int(v*20) for v in vals])
def dec(b,e):
    if e=="f32": return struct.unpack(f"<{len(b)//4}f",b)
    if e=="f16": return struct.unpack(f"<{len(b)//2}e",b)
    if e=="i32": return struct.unpack(f"<{len(b)//4}i",b)
def sh(s,e): return "x".join(map(str,s))+"x"+e

def run(name, extra=()):
    g=G(); outs=cases[name](g); p=f"{D}/{name}"
    open(p+".mlir","w").write(g.text(outs))
    rnd=random.Random(1); ins=[]
    for i,(a,s,e) in enumerate(g.args):
        n=1
        for d in s: n*=d
        open(f"{p}.{i}.bin","wb").write(enc([rnd.uniform(-1,1) for _ in range(n)],e))
        ins.append(f"--input={sh(s,e)}=@{p}.{i}.bin")
    res={}
    for tag,fl in (("ref",[]),("sme",SME)):
        dd=f"{p}_{tag}"; shutil.rmtree(dd,ignore_errors=True); os.makedirs(dd)
        r=subprocess.run([T+"/iree-compile",p+".mlir",*BASE,*fl,*extra,f"--iree-hal-dump-executable-files-to={dd}","-o",dd+".vmfb"],capture_output=True,text=True)
        if r.returncode:
            err=[l for l in r.stderr.splitlines() if "error" in l]
            return "COMPILE_FAIL "+(err[0].split("error:")[-1][:110] if err else r.stderr[:100])
        o=[f"--output=@{dd}.{i}.out" for i in range(len(outs))]
        r=subprocess.run([T+"/iree-run-module","--device=local-sync",f"--module={dd}.vmfb","--function=f",*ins,*o],capture_output=True,text=True)
        if r.returncode: return "RUN_FAIL "+(r.stderr+r.stdout)[:150]
        res[tag]=[dec(open(f"{dd}.{i}.out","rb").read(),outs[i][2]) for i in range(len(outs))]
    err=max(abs(x-y)/(1+abs(x)) for a,b in zip(res["ref"],res["sme"]) for x,y in zip(a,b))
    ll="".join(open(f).read() for f in glob.glob(f"{p}_sme/*codegen.ll"))
    used=sorted(set(re.findall(r"call void @iree_uk_(\w+?)_arm_sme2",ll)))
    ok = err<2e-2
    if ARGS.ukernels=="inner_tiled" and (name in FUSED) != any("relu" in u for u in used):
        return f"BAD unexpected fusion choice {used}"
    return f"{'OK ' if ok else 'BAD'} err={err:.2g} {' '.join(used) or '(fallback)'}"

if __name__=="__main__":
    names=ARGS.cases or list(cases)
    with ThreadPoolExecutor(6) as ex: res=list(ex.map(run,names))
    for n,r in zip(names,res): print(f"{n:16s} {r}")
    bad=sum(not r.startswith("OK") for r in res)
    print(f"{len(res)-bad}/{len(res)} passed")
    if not ARGS.keep: shutil.rmtree(D, ignore_errors=True)
    sys.exit(1 if bad else 0)
