---- MODULE MC ----
EXTENDS Dispatch, TLC
W == {"w1", "w2"}
OwnerDef == ("a1" :> "w1") @@ ("a2" :> "w1") @@ ("b1" :> "w2") @@ ("b2" :> "w2")
(* Overlapping and disjoint programs interleaved with transfers in both directions. *)
OpsDef == <<
  [kind |-> "prog", devs |-> {"a1", "b1"}],
  [kind |-> "xfer", src |-> "a2", dst |-> "b2"],
  [kind |-> "prog", devs |-> {"a1", "a2", "b1", "b2"}],
  [kind |-> "prog", devs |-> {"b1", "b2"}],
  [kind |-> "xfer", src |-> "b1", dst |-> "a1"],
  [kind |-> "prog", devs |-> {"a1", "b1"}]
>>
====
