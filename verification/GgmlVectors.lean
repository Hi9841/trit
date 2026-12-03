import GgmlQuants
import Lean.Elab.Command
import Lean.Util.CollectAxioms

open Lean in
run_cmd do
  let env ← getEnv
  let some model := env.getModuleIdx? `GgmlQuants | throwError "model not imported"
  let mut theorems := 0
  for (name, info) in env.constants.toList do
    if env.getModuleIdxFor? name == some model then
      if let .axiomInfo _ := info then throwError "local axiom {name} is not allowed"
      if info.isTheorem then
        theorems := theorems + 1
        for axiomName in ← collectAxioms name do
          unless #[``propext, ``Quot.sound, ``Classical.choice].contains axiomName do
            throwError "{name} depends on unexpected axiom {axiomName}"
  if theorems == 0 then throwError "GgmlQuants contains no theorems"

open Trit.GgmlQuants

private def hexDigit (n : Nat) : Char :=
  if n < 10 then Char.ofNat (48 + n) else Char.ofNat (87 + n)

private def hexByte (b : UInt8) : String :=
  String.mk [hexDigit (b.toNat / 16), hexDigit (b.toNat % 16)]

private def toHex (bs : List UInt8) : String :=
  String.join (bs.map hexByte)

private def mkQ4_0 : List UInt8 :=
  let b0 : List UInt8 :=
    [0x00, 0x40,
     0x00, 0xFF, 0x0F, 0xF0, 0x88, 0x1E, 0x79, 0xA5,
     0x5A, 0x08, 0x80, 0x3C, 0xC3, 0x47, 0xB2, 0x6D]
  -- Block 1 uses d = -3 with no nibble equal to 8, so no dequantized entry is -0.0.
  let b1 : List UInt8 :=
    [0x00, 0xC2,
     0x00, 0xFF, 0x0F, 0xF0, 0x17, 0x71, 0x9E, 0xE9,
     0x26, 0x62, 0xAD, 0xDA, 0x35, 0x53, 0xBC, 0xCB]
  b0 ++ b1

private def mkQ4_1 : List UInt8 :=
  let b0 : List UInt8 :=
    [0x00, 0x40, 0x00, 0xC2,
     0x00, 0xFF, 0x0F, 0xF0, 0x88, 0x1E, 0x79, 0xA5,
     0x5A, 0x08, 0x80, 0x3C, 0xC3, 0x47, 0xB2, 0x6D]
  let b1 : List UInt8 :=
    [0x00, 0x3C, 0x00, 0x00,
     0xFF, 0x00, 0xF0, 0x0F, 0x29, 0x92, 0x4B, 0xB4,
     0x6D, 0xD6, 0x13, 0x31, 0x57, 0x75, 0x8E, 0xE8]
  b0 ++ b1

private def mkQ5_0 : List UInt8 :=
  let b0 : List UInt8 :=
    [0x00, 0x40,
     0x0F, 0xF0, 0x55, 0xAA,
     0x00, 0xFF, 0x0F, 0xF0, 0x88, 0x1E, 0x79, 0xA5,
     0x5A, 0x08, 0x80, 0x3C, 0xC3, 0x47, 0xB2, 0x6D]
  let b1 : List UInt8 :=
    [0x00, 0x42,
     0x5A, 0xA5, 0xFF, 0x00,
     0xFF, 0x00, 0xF0, 0x0F, 0x00, 0x11, 0x22, 0x33,
     0xCC, 0xDD, 0xEE, 0xFF, 0x18, 0x81, 0x7F, 0xF7]
  b0 ++ b1

private def mkQ5_1 : List UInt8 :=
  let b0 : List UInt8 :=
    [0x00, 0x40, 0x00, 0xBC,
     0x0F, 0xF0, 0x55, 0xAA,
     0x00, 0xFF, 0x0F, 0xF0, 0x88, 0x1E, 0x79, 0xA5,
     0x5A, 0x08, 0x80, 0x3C, 0xC3, 0x47, 0xB2, 0x6D]
  let b1 : List UInt8 :=
    [0x00, 0x3C, 0x00, 0x00,
     0xA5, 0x5A, 0x00, 0xFF,
     0x00, 0xFF, 0xF0, 0x0F, 0x19, 0x91, 0x2B, 0xB2,
     0x4D, 0xD4, 0x6E, 0xE6, 0x37, 0x73, 0x5C, 0xC5]
  b0 ++ b1

private def k4BodyByte (i : Nat) : UInt8 :=
  match i % 8 with
  | 0 => 0x00
  | 1 => 0xFF
  | 2 => 0x0F
  | 3 => 0xF0
  | _ => UInt8.ofNat ((i * 29 + 17) % 256)

private def mkQ4_K : List UInt8 :=
  let scales0 : List UInt8 :=
    [0xC1, 0x42, 0x83, 0x3F, 0xDF, 0x6A, 0x95, 0xE4, 0x5B, 0xA7, 0xF0, 0x0F]
  let scales1 : List UInt8 :=
    [0x00, 0xFF, 0x40, 0x80, 0xC0, 0x3F, 0x7F, 0xBF, 0x12, 0x34, 0xCD, 0xEF]
  let qs0 := (List.range 128).map k4BodyByte
  let qs1 := (List.range 128).map fun i => k4BodyByte (i + 3)
  ([0x00, 0x40, 0x00, 0x3C] : List UInt8) ++ scales0 ++ qs0 ++
  ([0x00, 0x3C, 0x00, 0x42] : List UInt8) ++ scales1 ++ qs1

private def q5kQhByte (i : Nat) : UInt8 :=
  match i % 10 with
  | 0 => 0x00
  | 1 => 0xFF
  | 2 => 0x0F
  | 3 => 0xF0
  | 4 => 0xAA
  | 5 => 0x55
  | 6 => 0x01
  | 7 => 0x10
  | 8 => 0x80
  | _ => UInt8.ofNat ((i * 37 + 11) % 256)

private def mkQ5_K : List UInt8 :=
  let scales0 : List UInt8 :=
    [0xC1, 0x42, 0x83, 0x3F, 0xDF, 0x6A, 0x95, 0xE4, 0x5B, 0xA7, 0xF0, 0x0F]
  let scales1 : List UInt8 :=
    [0x3F, 0xC0, 0x81, 0x43, 0x07, 0xF8, 0x99, 0x66, 0xAB, 0xCD, 0xE0, 0x0E]
  let qh0 := (List.range 32).map q5kQhByte
  let qh1 := (List.range 32).map fun i => q5kQhByte (i + 5)
  let ql0 := (List.range 128).map k4BodyByte
  let ql1 := (List.range 128).map fun i => k4BodyByte (i + 5)
  ([0x00, 0x40, 0x00, 0x3C] : List UInt8) ++ scales0 ++ qh0 ++ ql0 ++
  ([0x00, 0x3C, 0x00, 0x42] : List UInt8) ++ scales1 ++ qh1 ++ ql1

private def mkQ6_K : List UInt8 :=
  -- Block 0: d = 2. For l < 16 (even scale slots), scales are positive so q = -32, 0, 31 are safe.
  -- For l >= 16 (odd scale slots), scales are negative and both nibbles stay nonzero so q != 0.
  let ql0 := (List.range 128).map fun i =>
    if i % 32 < 16 then
      k4BodyByte i
    else
      let lo := ((i * 7 + 1) % 15) + 1
      let hi := ((i * 11 + 3) % 15) + 1
      UInt8.ofNat (lo + 16 * hi)
  let qh0 : List UInt8 := (List.range 64).map fun i =>
    match i % 4 with
    | 0 => 0x00
    | 1 => 0x55
    | 2 => 0xAA
    | _ => 0xFF
  let sc0 : List UInt8 :=
    [0x01, 0x80, 0x03, 0xFD, 0x7F, 0xFF, 0x02, 0xFE,
     0x05, 0xFB, 0x0B, 0xEF, 0x11, 0xC0, 0x1F, 0x81]
  -- Block 1: d = 1. For l < 16 (even scale slots), qh avoids 2-bit code 2 so q != 0 even when sc < 0.
  -- For l >= 16 (odd scale slots), scales are 0 and qh = 0xFF makes every q >= 16 (+0.0).
  let ql1 : List UInt8 := (List.range 128).map fun i =>
    k4BodyByte (i + 1)
  let qh1 : List UInt8 := (List.range 64).map fun i =>
    if i % 32 < 16 then
      match i % 3 with
      | 0 => 0x00
      | 1 => 0x55
      | _ => 0xFF
    else
      0xFF
  let sc1 : List UInt8 :=
    [0x80, 0x00, 0xFF, 0x00, 0x7F, 0x00, 0x01, 0x00,
     0xFD, 0x00, 0x03, 0x00, 0xFE, 0x00, 0x02, 0x00]
  ql0 ++ qh0 ++ sc0 ++ ([0x00, 0x40] : List UInt8) ++
  ql1 ++ qh1 ++ sc1 ++ ([0x00, 0x3C] : List UInt8)

private def evalTwoBlocks (name : String) (bt : BlockType) (bytes : List UInt8) : IO String := do
  let (values, stride) := blockSpec bt
  if bytes.length != 2 * stride then
    throw <| IO.userError s!"{name} expected {2 * stride} bytes, got {bytes.length}"
  let b0 := bytes.take stride
  let b1 := (bytes.drop stride).take stride
  let some ys0 := evalBlock bt b0
    | throw <| IO.userError s!"{name} block 0 returned none"
  let some ys1 := evalBlock bt b1
    | throw <| IO.userError s!"{name} block 1 returned none"
  if ys0.length != values || ys1.length != values then
    throw <| IO.userError s!"{name} value count mismatch"
  let vals := ys0 ++ ys1
  let csv := String.intercalate "," (vals.map toString)
  pure s!"{name} {toHex bytes} {csv}"

def main : IO Unit := do
  let cases : List (String × BlockType × List UInt8) :=
    [ ("Q4_0", .q4_0, mkQ4_0)
    , ("Q4_1", .q4_1, mkQ4_1)
    , ("Q5_0", .q5_0, mkQ5_0)
    , ("Q5_1", .q5_1, mkQ5_1)
    , ("Q4_K", .q4_k, mkQ4_K)
    , ("Q5_K", .q5_k, mkQ5_K)
    , ("Q6_K", .q6_k, mkQ6_K)
    ]
  for (name, bt, bytes) in cases do
    IO.println (← evalTwoBlocks name bt bytes)
