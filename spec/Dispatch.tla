---------------------------- MODULE Dispatch ----------------------------
(* Ordering model of the sequencer -> worker -> PjRt -> GPU/NCCL dispatch path.
   Ops are SPMD programs (collectives over a device set, compute stream) or point-to-point transfers
   (one sender and one receiver kernel, device-to-device stream). Each worker applies its inbox in order on
   one thread; the first use of a device set rendezvouses all its participants and waits for those devices to
   go idle (XLA clique init calls SynchronizeAllActivity). A collective/P2P kernel completes only when the
   matching kernel is resident on every participant; at most Cap NCCL kernels are resident per device. *)
EXTENDS Naturals, Sequences, FiniteSets

CONSTANTS Workers, Owner, Ops, Sequenced, ImplicitOrder, Cap

Devices == DOMAIN Owner
N == Len(Ops)
OpIds == 1..N
Parts(o) == IF Ops[o].kind = "prog" THEN Ops[o].devs ELSE {Ops[o].src, Ops[o].dst}
Stream(o) == IF Ops[o].kind = "prog" THEN "c" ELSE "x"
Clique(o) == IF Ops[o].kind = "prog" THEN [set |-> Ops[o].devs, pair |-> <<>>]
                                       ELSE [set |-> {}, pair |-> <<Ops[o].src, Ops[o].dst>>]
WorkersOf(o) == {Owner[d] : d \in Parts(o)}

VARIABLES
  issued,     \* per worker: ops already delivered to its inbox (Sequenced: identical prefixes of the log)
  inbox,      \* per worker: FIFO of op ids
  arrived,    \* set of <<worker, op>> blocked in a clique-init rendezvous
  cliques,    \* initialized cliques
  queue,      \* queue[d][s]: launched, not yet completed kernels on stream s of device d
  order,      \* order[d]: kernels in host launch order on device d (for implicit NCCL ordering)
  resident,   \* resident[d]: kernels occupying SMs on d
  done        \* completed ops

vars == <<issued, inbox, arrived, cliques, queue, order, resident, done>>

Init ==
  /\ issued = [w \in Workers |-> {}]
  /\ inbox = [w \in Workers |-> <<>>]
  /\ arrived = {}
  /\ cliques = {}
  /\ queue = [d \in Devices |-> [s \in {"c", "x"} |-> <<>>]]
  /\ order = [d \in Devices |-> <<>>]
  /\ resident = [d \in Devices |-> {}]
  /\ done = {}

(* Sequencer: append the next log entry to every inbox at once. Bypass: each worker receives the ops in its
   own order (independent controllers issuing the same programs). *)
Deliver(w, o) ==
  /\ o \notin issued[w]
  /\ IF Sequenced THEN o = Cardinality(issued[w]) + 1 ELSE TRUE
  /\ issued' = [issued EXCEPT ![w] = @ \cup {o}]
  /\ inbox' = [inbox EXCEPT ![w] = Append(@, o)]
  /\ UNCHANGED <<arrived, cliques, queue, order, resident, done>>

Idle(d) == queue[d]["c"] = <<>> /\ queue[d]["x"] = <<>>

Launch(w, o) ==
  /\ queue' = [d \in Devices |->
       IF d \in Parts(o) /\ Owner[d] = w
       THEN [queue[d] EXCEPT ![Stream(o)] = Append(@, o)] ELSE queue[d]]
  /\ order' = [d \in Devices |->
       IF d \in Parts(o) /\ Owner[d] = w THEN Append(order[d], o) ELSE order[d]]

(* Worker thread: skip ops without local devices; otherwise rendezvous for clique init, then launch. *)
Apply(w) ==
  /\ inbox[w] # <<>>
  /\ LET o == Head(inbox[w]) IN
       IF w \notin WorkersOf(o) THEN
         /\ inbox' = [inbox EXCEPT ![w] = Tail(@)]
         /\ UNCHANGED <<issued, arrived, cliques, queue, order, resident, done>>
       ELSE IF Clique(o) \in cliques THEN
         /\ inbox' = [inbox EXCEPT ![w] = Tail(@)]
         /\ Launch(w, o)
         /\ UNCHANGED <<issued, arrived, cliques, resident, done>>
       ELSE
         /\ <<w, o>> \notin arrived
         /\ arrived' = arrived \cup {<<w, o>>}
         /\ UNCHANGED <<issued, inbox, cliques, queue, order, resident, done>>

(* All participants arrived and their devices drained: the clique exists and every participant launches. *)
CliqueInit(o) ==
  /\ Clique(o) \notin cliques
  /\ \A w \in WorkersOf(o) : <<w, o>> \in arrived
  /\ \A d \in Parts(o) : Idle(d)
  /\ cliques' = cliques \cup {Clique(o)}
  /\ arrived' = arrived \ {<<w, o>> : w \in WorkersOf(o)}
  /\ inbox' = [w \in Workers |-> IF w \in WorkersOf(o) THEN Tail(inbox[w]) ELSE inbox[w]]
  /\ queue' = [d \in Devices |->
       IF d \in Parts(o) THEN [queue[d] EXCEPT ![Stream(o)] = Append(@, o)] ELSE queue[d]]
  /\ order' = [d \in Devices |-> IF d \in Parts(o) THEN Append(order[d], o) ELSE order[d]]
  /\ UNCHANGED <<issued, resident, done>>

Heads(d) == {queue[d][s][1] : s \in {s2 \in {"c", "x"} : queue[d][s2] # <<>>}}
Pos(d, o) == CHOOSE i \in 1..Len(order[d]) : order[d][i] = o

(* A stream head becomes resident if an SM slot is free; with implicit ordering only in host launch order. *)
Reside(d, o) ==
  /\ o \in Heads(d) \ resident[d]
  /\ Cardinality(resident[d]) < Cap
  /\ ImplicitOrder => \A p \in Heads(d) \ resident[d] : Pos(d, o) <= Pos(d, p)
  /\ resident' = [resident EXCEPT ![d] = @ \cup {o}]
  /\ UNCHANGED <<issued, inbox, arrived, cliques, queue, order, done>>

Complete(o) ==
  /\ o \notin done
  /\ \A d \in Parts(o) : o \in resident[d]
  /\ done' = done \cup {o}
  /\ resident' = [d \in Devices |-> resident[d] \ {o}]
  /\ queue' = [d \in Devices |->
       IF d \in Parts(o) THEN [queue[d] EXCEPT ![Stream(o)] = Tail(@)] ELSE queue[d]]
  /\ UNCHANGED <<issued, inbox, arrived, cliques, order>>

Finished == done = OpIds /\ UNCHANGED vars

Next ==
  \/ \E w \in Workers, o \in OpIds : Deliver(w, o)
  \/ \E w \in Workers : Apply(w)
  \/ \E o \in OpIds : CliqueInit(o)
  \/ \E d \in Devices, o \in OpIds : Reside(d, o)
  \/ \E o \in OpIds : Complete(o)
  \/ Finished

Spec == Init /\ [][Next]_vars

(* Every worker's inbox is a prefix of the one log (sequencer invariant I1). *)
LogPrefix == Sequenced => \A w \in Workers : \A i \in 1..Len(inbox[w]) : inbox[w][i] <= Cardinality(issued[w])

(* Per-device launch order is the log order restricted to that device (I1); P2P pairs match (I3). *)
DeviceOrder == Sequenced => \A d \in Devices : \A i, j \in 1..Len(order[d]) : i < j => order[d][i] < order[d][j]
=============================================================================
