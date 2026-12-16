/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import TorchLean.CUDA.Kernel.Gradient
public import TorchLean.NN.LibTorch.TableLookup
public import TorchLeanTest.Harness

/-!
# Piecewise-linear table lookup as a checked kernel

`Kernel.TableLookup.program` against a host reference written with array reads, on binary64
tensors (`Program.run`) and on binary32 tensors in binary64 arithmetic (`Program.runBinary32`).
Every table sample, coordinate and cotangent of the fixture is a small dyadic number, so the values
and the pullbacks are exact in both. The coordinates cover both clamps, the nodes of the grid, its
last node, interior points and a repeated segment, and the layer indices cover both layer clamps.
The pullbacks are those of `Program.gradient`: to the coordinate the cotangent times the slope of
the segment, to the table the interpolation weights of the lookups that read each sample, and to
the layer index zero. A NaN coordinate and a NaN layer index each give a NaN, a layer index is
rounded to the nearest layer, and one layer is the single-row lookup.

The addressing is checked on a table that is not stored: the source function of the kernel
(`Program.reference`) reads a table whose sample at an address is that address, so the value at a
node is the address the kernel computed. In a table of three layers of `2^24 + 4` samples,
`width - 1` is not a binary32 number and rounds to `width`, so a clamp in binary32 would leave the
layer; the kernel's clamps are on indices. Layer indices and coordinates past `2^64`, the
infinities included, saturate to the last layer and the last sample.

The source generated for binary32 buffers declares `float` buffers and `double` arithmetic. On
CUDA every tensor result has the bits of the CPU run, and `Buffer.tableLookup` on resident binary32
and binary64 buffers gives the values of the CPU run and rejects a table of another size, an empty
table, a layer buffer of another size and buffers of two dtypes.
-/

@[expose] public section

namespace TorchLeanTest.CUDA.TableLookup
open TorchLean

open Backend.Device TorchLean.Tensor
open scoped Kernel

/-- The reference lookup at binary64 arrays: the values, the coordinate cotangent and the table
cotangent. -/
def reference (layers width : Nat) (table coords layer seed : Array Float) :
    Array Float × Array Float × Array Float := Id.run do
  let last := Float.ofNat (width - 1)
  let mut values := #[]
  let mut dCoords := #[]
  let mut dTable := Array.replicate (layers * width) 0.0
  for i in [0:coords.size] do
    let c := coords[i]!
    let u := max 0.0 (min c last)
    let column := u.floor
    let w := u - column
    let next := min (column + 1.0) last
    let row := max 0.0 (min (layer[i]! + 0.5).floor (Float.ofNat (layers - 1)))
    let lower := (row * Float.ofNat width + column).toUInt64.toNat
    let upper := (row * Float.ofNat width + next).toUInt64.toNat
    let slope := table[upper]! - table[lower]!
    let g := seed[i]!
    values := values.push (table[lower]! + w * slope)
    dCoords := dCoords.push (if 0.0 < c && c < last then g * slope else 0.0)
    dTable := dTable.modify lower (· + g * (1.0 - w))
    dTable := dTable.modify upper (· + g * w)
  return (values, dCoords, dTable)

/-- The binary64 tensor of `values`. -/
def tensor64 (values : Array Float) : Tensor Float [values.size] :=
  Tensor.ofFn fun i => values[i.val]!

/-- The binary32 tensor of `values`. -/
def tensor32 (values : Array Float) : Tensor Float32 [values.size] :=
  Tensor.ofFn fun i => values[i.val]!.toFloat32

/-- Fail unless `actual`, the binary64 values of a result, has the bits of `expected`, except that
a zero matches a zero of either sign. -/
def assertEq (label : String) (actual expected : Array Float) : IO Unit := do
  unless actual.size == expected.size do
    throw <| IO.userError s!"{label}: {actual.size} values, expected {expected.size}"
  for i in [0:expected.size] do
    unless actual[i]! == expected[i]! do
      throw <| IO.userError s!"{label}[{i}]: {actual[i]!}, expected {expected[i]!}"

/-- Run `program` with `n` outputs on binary64 tensors, on the CPU and, when `device` is CUDA, on
the GPU, whose result must have the bits of the CPU run. The result is the CPU values. -/
def run64 (label : String) (device : Backend.Device) (program : Kernel.Program Float)
    {shapes : List Shape} (inputs : TensorPack Float shapes) (n : Nat) : IO (Array Float) := do
  let expected ← program.run inputs [n]
  if device == .cuda then
    let actual ← program.run inputs [n] (device := .cuda)
    for i in List.finRange n do
      unless actual[i].toBits == expected[i].toBits do
        throw <| IO.userError s!"{label} (binary64)[{i}]: CUDA bits {actual[i].toBits}, \
          CPU bits {expected[i].toBits}"
  pure (Array.ofFn fun (i : Fin n) => expected[i])

/-- Run `program` with `n` outputs on binary32 tensors in binary64 arithmetic, as `run64`. -/
def run32 (label : String) (device : Backend.Device) (program : Kernel.Program Float)
    {shapes : List Shape} (inputs : TensorPack Float32 shapes) (n : Nat) : IO (Array Float) := do
  let expected ← program.runBinary32 inputs [n]
  if device == .cuda then
    let actual ← program.runBinary32 inputs [n] (device := .cuda)
    for i in List.finRange n do
      unless actual[i].toBits == expected[i].toBits do
        throw <| IO.userError s!"{label} (binary32)[{i}]: CUDA bits {actual[i].toBits}, \
          CPU bits {expected[i].toBits}"
  pure (Array.ofFn fun (i : Fin n) => expected[i].toFloat)

/-- The two layers of four samples of the fixture. -/
def table : Array Float := #[1.0, 3.0, 2.0, -4.0, 0.5, 0.25, 8.0, -1.0]

/-- Coordinates below, at, inside and past the grid `0, 1, 2, 3`. -/
def coords : Array Float := #[-1.5, 0.0, 0.25, 1.0, 1.5, 1.75, 2.5, 3.0, 7.0, 0.75]

/-- Layer indices in, past and below the two layers. -/
def layer : Array Float := #[0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 5.0, -2.0]

/-- The cotangents of the ten lookups. -/
def seed : Array Float := #[1.0, 2.0, -1.0, 0.5, 4.0, -2.0, 1.0, 3.0, 0.25, 8.0]

/-- The lookup of `coords` in the layers `layer` of `table`, of `layers` layers of `width`
samples, and its three pullbacks at the cotangents `seed`, against `reference`, on binary64 and
on binary32 tensors. -/
def check (label : String) (layers width : Nat) (table coords layer seed : Array Float)
    (device : Backend.Device) : IO Unit := do
  let program := Kernel.TableLookup.program layers.toUInt64 width.toUInt64
  let n := coords.size
  let (values, dCoords, dTable) := reference layers width table coords layer seed
  let outputs := [("forward", program, n, values),
    ("layer pullback", program.gradient 3 0 n.toUInt64, layer.size, layer.map fun _ => 0.0),
    ("coordinate pullback", program.gradient 3 1 n.toUInt64, n, dCoords),
    ("table pullback", program.gradient 3 2 n.toUInt64, table.size, dTable)]
  for (name, kernel, count, expected) in outputs do
    assertEq s!"table lookup, {label}: {name} (binary64)"
      (← run64 name device kernel (.cons (tensor64 layer) (.cons (tensor64 coords)
        (.cons (tensor64 table) (.cons (tensor64 seed) .nil)))) count) expected
    assertEq s!"table lookup, {label}: {name} (binary32)"
      (← run32 name device kernel (.cons (tensor32 layer) (.cons (tensor32 coords)
        (.cons (tensor32 table) (.cons (tensor32 seed) .nil)))) count) expected

/-- A NaN coordinate and a NaN layer index each give a NaN, and layer indices round to the nearest
layer, a tie upward: `0.49` and `-0.75` read layer `0`, and `0.5`, `1.4` and `0.75` layer `1`. -/
def checkLayers (device : Backend.Device) : IO Unit := do
  let nan : Float := 0.0 / 0.0
  let program := Kernel.TableLookup.program 2 4
  let coords := #[nan, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5]
  let layer := #[0.0, nan, 1.0, 0.49, -0.75, 0.5, 1.4, 0.75]
  let expected := #[4.125, 2.5, 2.5, 4.125, 4.125, 4.125]
  let wide ← run64 "layers" device program
    (.cons (tensor64 layer) (.cons (tensor64 coords) (.cons (tensor64 table) .nil))) 8
  let narrow ← run32 "layers" device program
    (.cons (tensor32 layer) (.cons (tensor32 coords) (.cons (tensor32 table) .nil))) 8
  for (name, values) in [("binary64", wide), ("binary32", narrow)] do
    unless values[0]!.isNaN && values[1]!.isNaN do
      throw <| IO.userError s!"table lookup at NaN ({name}): {values[0]!} and {values[1]!}"
    assertEq s!"table lookup, rounded layers ({name})" (values.extract 2 8) expected

/-- The value of the source function of the lookup at the layer index `layer` and the coordinate
`u`, on a table of `layers * width` samples whose sample at an address is that address. -/
def address (layers width : UInt64) (layer u : Float) : Except Kernel.Error Float :=
  (Kernel.TableLookup.program layers width).reference (fun operand index =>
    if operand == 0 then .ok layer
    else if operand == 1 then .ok u
    else if index.toNat < layers.toNat * width.toNat then .ok index.toFloat
    else .error (.bounds operand index (layers.toNat * width.toNat))) 0

/-- The addresses the kernel computes in a table of three layers of `2^24 + 4` samples, at binary32
layer indices and coordinates widened to binary64, and in a table of one layer. -/
def checkAddresses : IO Unit := do
  let width : UInt64 := 2 ^ 24 + 4
  let inf : Float := 1.0 / 0.0
  let narrow := fun (x : Float) => x.toFloat32.toFloat
  let cases : List (UInt64 × UInt64 × Float × Float × Float) :=
    [ (3, width, 0, narrow (2 ^ 24 + 3), 2 ^ 24 + 3)
    , (3, width, 0, 2 ^ 24 + 2, 2 ^ 24 + 2)
    , (3, width, 0, 2 ^ 24 + 2.5, 2 ^ 24 + 2.5)
    , (3, width, 0, inf, 2 ^ 24 + 3)
    , (3, width, 0, 1.0e30, 2 ^ 24 + 3)
    , (3, width, 1, inf, 2 * (2 ^ 24 + 4) - 1)
    , (3, width, 1, -inf, 2 ^ 24 + 4)
    , (3, width, 2, 0.5, 2 * (2 ^ 24 + 4) + 0.5)
    , (3, width, narrow 1.0e30, inf, 3 * (2 ^ 24 + 4) - 1)
    , (3, width, inf, 0, 2 * (2 ^ 24 + 4))
    , (3, width, -inf, 7, 7)
    , (1, 4, inf, 1.5, 1.5)
    , (1, 4, 1.0e30, 9, 3)
    , (1, 1, 3, 0.5, 0) ]
  for (layers, width, layer, u, expected) in cases do
    match address layers width layer u with
    | .ok value =>
      unless value == expected do
        throw <| IO.userError s!"table lookup address at layer {layer} of {layers}, coordinate \
          {u} of {width}: {value}, expected {expected}"
    | .error e => throw <| IO.userError s!"table lookup address at layer {layer} of {layers}, \
        coordinate {u} of {width}: {repr e}"
  -- `narrow (2 ^ 24 + 3)` is `2 ^ 24 + 4`, the width: a coordinate past the last sample, which the
  -- first case above keeps in its layer.
  unless narrow (2 ^ 24 + 3) == 2 ^ 24 + 4 do
    throw <| IO.userError "table lookup: 2^24 + 3 is a binary32 number"
  match address 0 4 0.5 1.5 with
  | .error (.bounds 2 _ 0) => pure ()
  | other => throw <| IO.userError s!"table lookup without layers: {repr other}"

/-- The source generated for binary32 buffers reads and writes `float` and computes in `double`. -/
def checkSource : IO Unit := do
  let program := Kernel.TableLookup.program 2 4
  let bits := fun x => (program.scalar.toBits x).toNat.toUInt64
  let source ← IO.ofExcept (Kernel.CUDA.emitStored .binary32 .binary64 bits 3 program.expression)
  let has (part : String) := (source.text.splitOn part).length > 1
  unless has "const float* input0" && has "const float* input2" && has "float* output" &&
      has "double " && !has "const double*" && !has "double* output" do
    throw <| IO.userError s!"table lookup: unexpected source\n{source.text}"

/-- `Buffer.tableLookup` on resident buffers of `dtype` against `reference`, and the arguments it
rejects. -/
def checkBuffers (dtype : LibTorch.DType) : IO Unit := do
  let buffer := fun (values : Array Float) => LibTorch.Buffer.ofFloatArrayIO ⟨values⟩ dtype
  let label := s!"table lookup on {repr dtype} buffers"
  let (layerBuf, coordsBuf, tableBuf) := (← buffer layer, ← buffer coords, ← buffer table)
  let values ← IO.ofExcept (LibTorch.Buffer.tableLookup 2 4 layerBuf coordsBuf tableBuf)
  unless values.dtype == dtype do
    throw <| IO.userError s!"{label}: the result is {repr values.dtype}"
  assertEq label (← LibTorch.Buffer.toFloatArrayIO values).data
    (reference 2 4 table coords layer seed).1
  let first ← buffer (table.extract 0 4)
  let zeros ← buffer (coords.map fun _ => 0.0)
  let flat ← IO.ofExcept (LibTorch.Buffer.tableLookup 1 4 zeros coordsBuf first)
  assertEq s!"{label}, one layer" (← LibTorch.Buffer.toFloatArrayIO flat).data
    (reference 1 4 (table.extract 0 4) coords (coords.map fun _ => 0.0) seed).1
  let lookup := fun layers width layer coords table =>
    IO.ofExcept (LibTorch.Buffer.tableLookup layers width layer coords table)
  Harness.refuses s!"{label}, a table of another size" "a table of 8 samples for 2 layers of 3"
    (lookup 2 3 layerBuf coordsBuf tableBuf)
  Harness.refuses s!"{label}, an empty table" "no layer or no sample"
    (lookup 1 0 layerBuf coordsBuf tableBuf)
  Harness.refuses s!"{label}, a table without layers" "no layer or no sample"
    (lookup 0 4 layerBuf coordsBuf tableBuf)
  Harness.refuses s!"{label}, a layer buffer of another size" "4 layer indices for 10 coordinates"
    (lookup 2 4 first coordsBuf tableBuf)
  let other := if dtype == .float32 then LibTorch.DType.float64 else .float32
  Harness.refuses s!"{label}, a layer buffer of another dtype" "differ in dtype"
    (do lookup 2 4 (← LibTorch.Buffer.ofFloatArrayIO ⟨layer⟩ other) coordsBuf tableBuf)

/-- Run the checks on the CPU and, when `device` is CUDA, compare every tensor result with the
GPU's and run the lookup on resident buffers. -/
def run (device : Backend.Device) : IO Unit := do
  check "two layers" 2 4 table coords layer seed device
  check "one layer" 1 4 (table.extract 0 4) coords (coords.map fun _ => 0.0) seed device
  checkLayers device
  checkAddresses
  checkSource
  if device == .cuda then
    checkBuffers .float32
    checkBuffers .float64
  IO.println s!"  table lookup kernel ({if device == .cuda then "CUDA" else "CPU"}): passed"

end TorchLeanTest.CUDA.TableLookup
