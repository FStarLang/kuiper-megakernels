module KPlay.Spec.Review

(* Top-level review statement for the LUCE Qwen3.5-0.8B greedy BF16 decode,
   phrased in the typed specification KPlay.Spec.

   For each role (base: pinned HF transformers reference; optimized: Luce
   megakernel), a run whose caller inputs have the expected lengths and whose
   kernel families satisfy their relations produces outputs that satisfy
   KPlay.Spec.postcondition, read through the layout-only views of
   KPlay.Spec.Bridge. Proved from KPlay.Review (which concludes the flat
   KPlay.SharedSpec.program_postcondition) and Bridge.program_to_typed. *)

module B = KPlay.Proof.Wiring.Base
module O = KPlay.Proof.Wiring.Optimized
module T = KPlay.Spec
module V = KPlay.Spec.Bridge

let base_input (r:B.run) : T.inputs = V.inputs_of r.B.input0 r.B.input1 r.B.input2

let optimized_input (r:O.run) : T.inputs = V.inputs_of r.O.input0 r.O.input1 r.O.input2

val base (r:B.run)
  : Lemma (requires B.input_lengths r /\ B.family_ok r)
          (ensures T.postcondition (base_input r)
                                   (V.outputs_of (B.output0 r) (B.output1 r)))

val optimized (r:O.run)
  : Lemma (requires O.input_lengths r /\ O.family_ok r)
          (ensures T.postcondition (optimized_input r)
                                   (V.outputs_of (O.output0 r) (O.output1 r)))

(* Run on the same caller buffers and decode steps, both roles satisfy the
   same typed guarantee. This does not assert equal tokens or hidden rows. *)
val same_guarantee (rb:B.run) (ro:O.run)
  : Lemma (requires B.input_lengths rb /\ B.family_ok rb /\
                    O.input_lengths ro /\ O.family_ok ro /\
                    rb.B.input0 == ro.O.input0 /\ rb.B.input1 == ro.O.input1 /\
                    rb.B.input2 == ro.O.input2)
          (ensures (let x = base_input rb in
                    T.postcondition x (V.outputs_of (B.output0 rb) (B.output1 rb)) /\
                    T.postcondition x (V.outputs_of (O.output0 ro) (O.output1 ro))))
