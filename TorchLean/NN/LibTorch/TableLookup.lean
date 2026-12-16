/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import TorchLean.NN.Kernel.TableLookup
public import TorchLean.CUDA.LibTorch.Buffer

/-!
# Piecewise-linear table lookup on resident buffers

`Buffer.tableLookup` runs the checked kernel `Kernel.TableLookup.program` on resident buffers: one
generated kernel reads the layer indices, the coordinates and the layered table and returns the
interpolated values in a fresh buffer. Every address is computed in the kernel, so no index buffer
is made and nothing is downloaded. The arithmetic is binary64. Binary64 buffers are read as they
are, and binary32 buffers are widened exactly and the result rounded once
(`Kernel.Launch.ofStored .binary32 .binary64`).

`Buffer.tableLookupLaunch` makes the launch after the checks that keep every read in the table:
the three buffers are native, of one dtype, binary32 or binary64, the table has exactly
`layers * width` samples with `0 < layers` and `0 < width`, and there is one layer index for each
coordinate. The launcher's bounds record checks the reads again on the device.
-/

@[expose] public section

namespace TorchLean
namespace LibTorch
namespace Buffer

/-- The launch of the lookup in a table of `layers` layers of `width` samples, after the checks on
the layer indices `layer`, the coordinates `coords` and the table `table`: native buffers of one
dtype, binary32 or binary64, `table` of `layers * width` samples, neither factor zero, and `layer`
of the size of `coords`. -/
def tableLookupLaunch (layers width : UInt64) (layer coords table : Buffer) :
    Except String Kernel.Launch := do
  let program := Kernel.TableLookup.program layers width
  let bits := fun x => (program.scalar.toBits x).toNat
  unless layers != 0 && width != 0 do
    throw "table lookup: the table has no layer or no sample"
  unless (size table).toNat == layers.toNat * width.toNat do
    throw s!"table lookup: a table of {(size table).toNat} samples for {layers} layers of {width}"
  unless size layer == size coords do
    throw s!"table lookup: {(size layer).toNat} layer indices for {(size coords).toNat} coordinates"
  unless [layer, coords, table].all fun b => b.dtype == table.dtype && b.format? == none do
    throw "table lookup: the layer indices, the coordinates and the table differ in dtype or have \
      a configured format"
  match table.dtype with
  | .float32 => Kernel.Launch.ofStored .binary32 .binary64 bits 3 program.expression
  | .float64 => Kernel.Launch.ofScalar program.scalar 3 program.expression
  | _ => throw "table lookup: the buffers are neither binary32 nor binary64"

/-- Linear interpolation of the coordinates `coords` in the layers `layer` of the layered table
`table`, of `layers` layers of `width` samples: `Kernel.TableLookup.program layers width` at every
coordinate, in a fresh buffer of the inputs' dtype. The inputs are borrowed and stay resident.
Failures are those of `tableLookupLaunch` and of `Kernel.Launch.runBuffers`. The device run is
foreign code that no theorem here covers. -/
def tableLookup (layers width : UInt64) (layer coords table : Buffer) : Except String Buffer := do
  let launch ← tableLookupLaunch layers width layer coords table
  launch.runBuffers #[layer, coords, table] (size coords).toUInt64

end Buffer
end LibTorch
end TorchLean
