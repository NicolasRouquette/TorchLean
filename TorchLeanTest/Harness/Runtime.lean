/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.CUDA.LibTorch.Buffer

/-!
# The CUDA policy of the test executables

Every selector of `nn_tests_suite` and `tree_tests` decides by `cudaChecks`, before it runs a
check, whether to run the CUDA checks: they run when the bridge has selected a CUDA device, a
build without LibTorch and a bridge on the host (`LibTorch.deviceKind`) skip them unless
`TORCHLEAN_REQUIRE_CUDA=1`, and a build with LibTorch whose bridge selected no device fails. The
CUDA checks run generated kernels throughout, which the host refuses, so on the host the suite runs
`CUDA.HostBridge.run` instead. `cudaPolicy` is that rule on a given runtime status and device kind.
-/

@[expose] public section

namespace TorchLeanTest.Harness.Runtime

open TorchLean.LibTorch (RuntimeStatus DeviceKind)

/-- Whether to run the CUDA checks under `status`, on a bridge of kind `kind`, when `required` says
CUDA must run: yes when a CUDA device is selected; no for the host or a build without LibTorch
that does not require CUDA; and an error otherwise. -/
def cudaPolicy (required : Bool) (status : RuntimeStatus) (kind : DeviceKind := .cuda) :
    Except String Bool :=
  match status with
  | .nativeAvailable =>
    if required && kind == .host then
      .error "TORCHLEAN_REQUIRE_CUDA=1, but the LibTorch bridge runs on the host: the SDK is \
        CPU-only, or TORCHLEAN_LIBTORCH_DEVICE=cpu selected the host"
    else .ok (kind == .cuda)
  | .notLinked =>
    if required then
      .error "TORCHLEAN_REQUIRE_CUDA=1, but this executable was built without LibTorch; rebuild \
        and run with `-K cuda=true`"
    else .ok false
  | .nativeUnavailable =>
    .error "TorchLean was built with LibTorch, but its bridge selected no device \
      (`LibTorch.unavailableReason`)"

/-- `cudaPolicy` for this process: CUDA is required when `TORCHLEAN_REQUIRE_CUDA` is `1`. With
`TORCHLEAN_REQUIRE_NATIVE=1` the bridge must be linked and have selected a device, a CUDA device or
the host: the check for a run with a CPU-only SDK. -/
def cudaChecks : IO Bool := do
  if (← IO.getEnv "TORCHLEAN_REQUIRE_NATIVE") == some "1" then
    TorchLean.LibTorch.requireNativeRuntime
  let required := (← IO.getEnv "TORCHLEAN_REQUIRE_CUDA") == some "1"
  IO.ofExcept (cudaPolicy required (← RuntimeStatus.query) (← TorchLean.LibTorch.deviceKind))

/-- Whether the bridge is linked and runs on the host. -/
def hostBridge : IO Bool := do
  return (← RuntimeStatus.query) == .nativeAvailable && (← TorchLean.LibTorch.deviceKind) == .host

end TorchLeanTest.Harness.Runtime
