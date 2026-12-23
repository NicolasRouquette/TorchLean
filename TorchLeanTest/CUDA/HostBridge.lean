/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.CUDA.LibTorch.Buffer
public import TorchLean.CUDA.Kernel.Table
public import TorchLeanExamples.Tree.Hylos
public import TorchLeanExamples.Tree.Unfolds
public import TorchLeanTest.Harness

/-!
# The LibTorch bridge on the host

The checks of a bridge that runs on the host (`LibTorch.deviceKind` is `.host`): a CPU-only SDK,
or `TORCHLEAN_LIBTORCH_DEVICE=cpu`. Buffers are host tensors there and ATen's CPU kernels compute.
In binary64, on entries with signed zeros, an infinity and a NaN: the upload and the download
return the words given; `add`, `sub`, `mul`, `div`, `abs`, `fmax` and `fmin` give the words of
Lean's `Float` operations, a NaN where Lean's is one; `exp`, `log` and `pow` are within `1e-14`
relative of Lean's; `axpy` rounds once, on the entries that tell a fused multiply-add from a
rounded product; and `reduceMean` of exactly summable entries is their mean. The allocator and
driver statistics read zero, `synchronize` and `emptyCache` return, device 0 names the host, and
what needs a CUDA device fails through `IO`: another device index, the allocator's memory
fraction and a generated kernel (a table kernel). `Tree.Hylo.run` and `Tree.Unfold.run` return
their host results. On a CUDA device `run` does nothing: the CUDA checks cover the bridge there.
-/

@[expose] public section

namespace TorchLeanTest.CUDA.HostBridge
open TorchLean TorchLean.LibTorch

/-- Whether `x` and `y` are the same word, or both NaN. -/
def same (x y : Float) : Bool :=
  x.toBits == y.toBits || (x.isNaN && y.isNaN)

/-- Fail unless `got` is `expected` entry by entry under `agree`. -/
def check (label : String) (agree : Float → Float → Bool) (got : FloatArray)
    (expected : Array Float) : IO Unit := do
  unless got.size == expected.size do
    throw <| IO.userError s!"host bridge: {label}: {got.size} entries, expected {expected.size}"
  for i in [0:expected.size] do
    unless agree got[i]! expected[i]! do
      throw <| IO.userError s!"host bridge: {label}[{i}]: {got[i]!}, expected {expected[i]!}"

/-- Whether `x` is within `1e-14` relative of `y`, or the same word, or both NaN. -/
def close (x y : Float) : Bool :=
  same x y || (x - y).abs ≤ 1e-14 * y.abs

/-- The ATen-backed operations on host tensors against Lean's `Float`. -/
def checkArithmetic : IO Unit := do
  let xs : Array Float := #[0.0, -0.0, 1.5, -2.25, 1e300, 1e-310, 1.0 / 0.0, 0.0 / 0.0, 3.0, 0.1]
  let ys : Array Float := #[-0.0, 0.0, 0.5, 4.0, 1e10, 2.0, 1.0, 1.0, -7.0, 0.2]
  let x := Buffer.ofFloatArray ⟨xs⟩ .float64
  let y := Buffer.ofFloatArray ⟨ys⟩ .float64
  unless Buffer.size x == 10 do
    throw <| IO.userError s!"host bridge: an upload of 10 entries has size {Buffer.size x}"
  check "round trip" same (Buffer.toFloatArray x) xs
  let binary (label : String) (f : Float → Float → Float) (b : Buffer) : IO Unit :=
    check label same (Buffer.toFloatArray b) (Array.zipWith f xs ys)
  binary "add" (· + ·) (Buffer.add x y)
  binary "sub" (· - ·) (Buffer.sub x y)
  binary "mul" (· * ·) (Buffer.mul x y)
  binary "div" (· / ·) (Buffer.div x y)
  check "abs" same (Buffer.toFloatArray (Buffer.abs x)) (xs.map Float.abs)
  let positive : Array Float := #[0.5, 1.0, 2.0, 10.0, 1e-3, 123.456]
  let exponent : Array Float := #[2.0, 0.5, -1.0, 3.0, 1.5, 0.25]
  let p := Buffer.ofFloatArray ⟨positive⟩ .float64
  let e := Buffer.ofFloatArray ⟨exponent⟩ .float64
  check "fmax" same (Buffer.toFloatArray (Buffer.fmax p e)) (Array.zipWith max positive exponent)
  check "fmin" same (Buffer.toFloatArray (Buffer.fmin p e)) (Array.zipWith min positive exponent)
  check "exp" close (Buffer.toFloatArray (Buffer.exp e)) (exponent.map Float.exp)
  check "log" close (Buffer.toFloatArray (Buffer.log p)) (positive.map Float.log)
  check "pow" close (Buffer.toFloatArray (Buffer.pow p e))
    (Array.zipWith Float.pow positive exponent)
  -- `(1 + 2^-52) * (1 - 2^-52) - 1` is `-2^-104` exactly; a rounded product gives `0`.
  let u : Float := Float.scaleB 1.0 (-52)
  let a := Buffer.ofFloatArray ⟨#[-1.0, 2.0]⟩ .float64
  let b := Buffer.ofFloatArray ⟨#[1.0 + u, 3.0]⟩ .float64
  check "axpy" same (Buffer.toFloatArray (Buffer.axpy a b (1.0 - u)))
    #[-(u * u), 2.0 + 3.0 * (1.0 - u)]
  check "full" same (Buffer.toFloatArray (Buffer.full 3 2.5 .float64)) #[2.5, 2.5, 2.5]
  check "zeros" same (Buffer.toFloatArray (Buffer.zeros 2 .float64)) #[0.0, 0.0]
  check "reduceMean" same
    (Buffer.toFloatArray (Buffer.reduceMean (Buffer.ofFloatArray ⟨#[1.0, 2.0, 3.0, 6.0]⟩ .float64)))
    #[3.0]
  IO.println "  host bridge: uploads, downloads and ATen's CPU arithmetic in binary64: ok"

open TorchLeanExamples.Tree in
/-- The controls on the host, the refusals of what needs a CUDA device, and the tree references. -/
def checkControls : IO Unit := do
  unless (← cudaAvailable) == false && (← deviceCount) == 0 || (← platform) != "host" do
    throw <| IO.userError "host bridge: a CPU-only SDK reports a CUDA device"
  requireNativeRuntime
  Harness.refuses "requireCudaDevice on the host" "runs on the host" requireCudaDevice
  let stats ← MemoryStats.read
  unless stats.allocatedBytes == 0 && stats.reservedBytes == 0 && stats.peakAllocatedBytes == 0 &&
      stats.peakReservedBytes == 0 && stats.deviceFreeBytes == 0 && stats.deviceTotalBytes == 0 do
    throw <| IO.userError s!"host bridge: allocator or driver memory is not zero: {repr stats}"
  synchronize
  emptyCache
  setDevice 0
  unless (← withDevice 0 (pure 7)) == 7 do
    throw <| IO.userError "host bridge: withDevice 0 did not run its action"
  Harness.refuses "device 1 on the host" "outside the visible count" (setDevice 1)
  Harness.refuses "withDevice 1 on the host" "outside the visible count" (withDevice 1 (pure ()))
  Harness.refuses "a memory fraction on the host" "needs a CUDA device"
    (setPerProcessMemoryFraction 0.5)
  let some table := (Kernel.Table.make
      (Kernel.Scalar.arithmetic (α := FloatLib.Floats.ExecFloat.Binary 5 2)) id :)
    | throw <| IO.userError "the table of the identity in 8 bits: Table.make found no table"
  Harness.refuses "a table kernel on the host" "needs a CUDA device" (table.runDevice #[1, 2, 3])
  let fib ← (Hylos.fibHylo (0.0 : Float) 1.0).run 64 ⟨#[0], #[#[5]], #[]⟩ #[]
  unless match fib with | #[.ok y] => y == 5 | _ => false do
    throw <| IO.userError "Tree.Hylo.run on the host bridge: fib 5 is not 5"
  let tree ← (Unfolds.ofRangeUnfold (α := Float)).run 64 ⟨#[0], #[#[0], #[1]], #[]⟩ #[#[2.5]]
  unless match tree with | #[.ok ⟨_, .node .leaf x .leaf⟩] => x == 2.5 | _ => false do
    throw <| IO.userError "Tree.Unfold.run on the host bridge: the range [0, 1) is not one node"
  IO.println "  host bridge: statistics read zero, device 0 is the host, CUDA-only controls and a \
    generated kernel are refused through IO, tree runs return their host results: ok"

/-- Run the host-bridge checks when the bridge runs on the host. -/
def run : IO Unit := do
  IO.println "=== The LibTorch bridge on the host ==="
  unless (← RuntimeStatus.query) == .nativeAvailable && (← deviceKind) == .host do
    IO.println "  skipped: the bridge does not run on the host"
    return
  checkArithmetic
  checkControls

end TorchLeanTest.CUDA.HostBridge
