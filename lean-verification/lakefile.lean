import Lake
open Lake DSL

package winding_pilot where
  -- Lean 4.19's bundled Mach-O linker omits a flag required by recent macOS dyld.
  moreLinkArgs := if System.Platform.isOSX then #["--ld-path=/usr/bin/ld"] else #[]

@[default_target]
lean_lib WindingPilot

@[default_target]
lean_exe pilot_bridge where
  root := `Main

@[default_target]
lean_exe galerkin_bridge where
  root := `GalerkinMain
