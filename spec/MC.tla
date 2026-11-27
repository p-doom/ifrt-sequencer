---- MODULE MC ----
EXTENDS Dispatch, TLC
W == {"w1", "w2", "w3"}
(* One worker per GPU, as the launcher runs them. *)
OwnerDef == ("a" :> "w1") @@ ("b" :> "w2") @@ ("c" :> "w3")
(* First uses create the cliques (and drain the devices); the steady state then reuses them, where a transfer
   handed to PjRt's thread can race the program applied after it. *)
OpsDef == <<
  [kind |-> "prog", devs |-> {"a", "b"}],
  [kind |-> "xfer", src |-> "a", dst |-> "b"],
  [kind |-> "xfer", src |-> "c", dst |-> "b"],
  [kind |-> "prog", devs |-> {"b", "c"}],
  [kind |-> "xfer", src |-> "a", dst |-> "b"],
  [kind |-> "prog", devs |-> {"a", "b"}],
  [kind |-> "xfer", src |-> "c", dst |-> "b"],
  [kind |-> "prog", devs |-> {"b", "c"}]
>>
====
