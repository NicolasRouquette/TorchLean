/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import TorchLean.NN.Kernel.Tensor
public import TorchLean.CUDA.Kernel.Elab

/-!
# Piecewise-linear table lookup as a checked kernel

A layered table is one input of `layers * width` samples, layer after layer: sample `c` of layer
`l` is at the address `l * width + c`. `TableLookup.program layers width` is the custom operation
that reads, at each output index, a layer index from input `0`, a coordinate `u` from input `1`
and the table from input `2`, and interpolates linearly in the selected layer on the grid
`0, 1, …, width - 1`:

- the layer is the layer index rounded to the nearest integer, a tie upward, and clamped to
  `[0, layers - 1]`;
- at `0 < u` with `⌊u⌋ < width - 1` the value is `a + (u - ⌊u⌋) * (b - a)`, with `a` the sample
  `⌊u⌋` of the layer and `b` the next one;
- at `u ≤ 0` it is the first sample of the layer and from `width - 1` on the last, bit for bit;
- a NaN coordinate or a NaN layer index gives that NaN.

The kernel computes the two addresses from the scalars it read, with the conversions
`Expr.toIndex` and `Expr.ofIndex` (`Float.toUInt64` and `UInt64.toFloat` in the source). The clamp
of the coordinate compares indices, `⌊u⌋ < width - 1`, and the clamp of the layer is index
arithmetic, so both are exact at every table size: no scalar `width - 1` or `layers - 1`, which
would round in a large table, decides a read. The layer is `⌊layer + 1/2⌋`, exact for every layer
index below `2^52`, and so for every binary32 one widened to binary64.

The operation is an ordinary `Kernel.Program`, built by `Program.of`: its expression evaluates to
the source function (`Program.evalAt_eq_reference`), `Program.eval` and `Program.run` evaluate it
on binary64 tensors, and `Program.evalBinary32` and `Program.runBinary32` on binary32 tensors,
which they widen exactly and round the result to once. For `0 < layers`, `0 < width` and
`layers * width < 2^64` every read is inside a table of `layers * width` samples. On other
dimensions, or on a shorter table, a read outside an input is the `.bounds` error of the evaluator
and an error of the GPU launcher's bounds record.
`TorchLean.LibTorch.Buffer.tableLookup` (`TorchLean/NN/LibTorch/TableLookup.lean`) checks the
dimensions and runs the operation on resident buffers.

`(TableLookup.program layers width).gradient 3 j n` is the pullback of `n` lookups to input `j`.
Its derivative theorem (`TorchLean.CUDA.Kernel.Gradient.FDeriv`) holds where the lookup is
`Expr.Regular`: away from the integer coordinates above zero, where the segment changes, from the
coordinate zero and from the half-integer layer indices. An integer layer index is regular, which
is why the layer is rounded and not truncated. The addresses are constant near a regular point, so
the pullback to the table gives each sample the interpolation weights of the lookups that read it,
the pullback to the coordinate is the slope of the segment, and the pullback to the layer index is
zero. Each gradient entry evaluates the tangent of all `n` outputs, so the pullback to the table
costs `layers * width * n` tangent evaluations.
-/

@[expose] public section

namespace TorchLean.Kernel.TableLookup

open scoped Kernel

/-- Linear interpolation in a layered table of `layers * width` samples: input `0` is the layer
index, input `1` the coordinate and input `2` the table.

A layer index below `1/2` selects the first layer, whose addresses need no offset, and is its own
branch, written out a second time: `Program.of` certifies the source branch by branch. From `1/2`
on, `over` is `1` when the rounded layer index `l` is past the last layer and `0` otherwise, so
`l - over * (l - (layers - 1))` is `l` clamped to `layers - 1`. -/
def program (layers width : UInt64) : Program Float :=
  Program.of (fun (read : Kernel.Reader Float) (i : UInt64) => (do
    let layer ← read 0 i
    let u ← read 1 i
    if 0.5 ≤ layer then do
      let l := (layer + 0.5).toUInt64
      let over := 1 - 1 / (l / layers + 1)
      let base := (l - over * (l - (layers - 1))) * width
      if 0 < u then do
        let k := u.toUInt64
        if k < width - 1 then do
          let a ← read 2 (base + k)
          let b ← read 2 (base + (k + 1))
          pure (a + (u - k.toFloat) * (b - a))
        else read 2 (base + (width - 1))
      else if u ≤ 0 then read 2 base
      else pure u
    else if layer < 0.5 then
      if 0 < u then do
        let k := u.toUInt64
        if k < width - 1 then do
          let a ← read 2 k
          let b ← read 2 (k + 1)
          pure (a + (u - k.toFloat) * (b - a))
        else read 2 (width - 1)
      else if u ≤ 0 then read 2 0
      else pure u
    else pure layer :
      Except Kernel.Error Float))

end TorchLean.Kernel.TableLookup
