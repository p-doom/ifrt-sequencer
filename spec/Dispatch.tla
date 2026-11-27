---------------------------- MODULE Dispatch ----------------------------
(* Ordering model of the sequencer -> worker -> PjRt -> GPU/NCCL dispatch path.
   Ops are SPMD programs (collectives over a device set, compute stream) or point-to-point transfers
   (one sender and one receiver kernel, device-to-device stream). Each worker applies its inbox in order on
   one thread; the first use of a device set rendezvouses all its participants and waits for those devices to
   go idle (XLA clique init calls SynchronizeAllActivity). Programs launch on the worker's thread (PjRt's
   single-device fast path); transfers are queued to PjRt's per-device thread and launch later. Before an op the
   worker waits for its earlier transfers: Wait = "none", "launch" (launched by that thread) or "landed"
   (completed; what the implementation can observe). A collective/P2P kernel completes only when the matching
   kernel is resident on every participant; at most Cap NCCL kernels are resident per device. *)
EXTENDS Naturals, Sequences, FiniteSets

CONSTANTS Workers, Owner, Ops, Sequenced, ImplicitOrder, Cap, Wait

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
  deferred,   \* deferred[d]: transfers queued to PjRt's thread for device d, not yet launched
  queue,      \* queue[d][s]: launched, not yet completed kernels on stream s of device d
  order,      \* order[d]: kernels in host launch order on device d (for implicit NCCL ordering)
  resident,   \* resident[d]: kernels occupying SMs on d
  done        \* completed ops

vars == <<issued, inbox, arrived, cliques, deferred, queue, order, resident, done>>

Init ==
  /\ issued = [w \in Workers |-> {}]
  /\ inbox = [w \in Workers |-> <<>>]
  /\ arrived = {}
  /\ cliques = {}
  /\ deferred = [d \in Devices |-> <<>>]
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
  /\ UNCHANGED <<arrived, cliques, deferred, queue, order, resident, done>>

Idle(d) == queue[d]["c"] = <<>> /\ queue[d]["x"] = <<>>

Local(w, o) == {d \in Parts(o) : Owner[d] = w}

(* A program's kernels go onto the stream now; a transfer goes to PjRt's per-device thread. *)
Start(ds, o) ==
  IF Ops[o].kind = "prog" THEN
    /\ queue' = [d \in Devices |-> IF d \in ds THEN [queue[d] EXCEPT !["c"] = Append(@, o)] ELSE queue[d]]
    /\ order' = [d \in Devices |-> IF d \in ds THEN Append(order[d], o) ELSE order[d]]
    /\ UNCHANGED deferred
  ELSE
    /\ deferred' = [d \in Devices |-> IF d \in ds THEN Append(deferred[d], o) ELSE deferred[d]]
    /\ UNCHANGED <<queue, order>>

(* Before applying an op, the worker waits for its earlier transfers as far as Wait says. *)
Settled(w) ==
  \A d \in {d2 \in Devices : Owner[d2] = w} :
    /\ Wait \in {"launch", "landed"} => deferred[d] = <<>>
    /\ Wait = "landed" => queue[d]["x"] = <<>>

(* Worker thread: skip ops without local devices; otherwise rendezvous for clique init, then launch. *)
Apply(w) ==
  /\ inbox[w] # <<>>
  /\ LET o == Head(inbox[w]) IN
       IF w \notin WorkersOf(o) THEN
         /\ inbox' = [inbox EXCEPT ![w] = Tail(@)]
         /\ UNCHANGED <<issued, arrived, cliques, deferred, queue, order, resident, done>>
       ELSE IF Clique(o) \in cliques THEN
         /\ Settled(w)
         /\ inbox' = [inbox EXCEPT ![w] = Tail(@)]
         /\ Start(Local(w, o), o)
         /\ UNCHANGED <<issued, arrived, cliques, resident, done>>
       ELSE
         /\ Settled(w)
         /\ <<w, o>> \notin arrived
         /\ arrived' = arrived \cup {<<w, o>>}
         /\ UNCHANGED <<issued, inbox, cliques, deferred, queue, order, resident, done>>

(* PjRt's per-device thread launches the next queued transfer. *)
ThreadLaunch(d) ==
  /\ deferred[d] # <<>>
  /\ queue' = [queue EXCEPT ![d]["x"] = Append(@, Head(deferred[d]))]
  /\ order' = [order EXCEPT ![d] = Append(@, Head(deferred[d]))]
  /\ deferred' = [deferred EXCEPT ![d] = Tail(@)]
  /\ UNCHANGED <<issued, inbox, arrived, cliques, resident, done>>

(* All participants arrived and their devices drained: the clique exists and every participant launches. *)
CliqueInit(o) ==
  /\ Clique(o) \notin cliques
  /\ \A w \in WorkersOf(o) : <<w, o>> \in arrived
  /\ \A d \in Parts(o) : Idle(d)
  /\ cliques' = cliques \cup {Clique(o)}
  /\ arrived' = arrived \ {<<w, o>> : w \in WorkersOf(o)}
  /\ inbox' = [w \in Workers |-> IF w \in WorkersOf(o) THEN Tail(inbox[w]) ELSE inbox[w]]
  /\ Start(Parts(o), o)
  /\ UNCHANGED <<issued, resident, done>>

Heads(d) == {queue[d][s][1] : s \in {s2 \in {"c", "x"} : queue[d][s2] # <<>>}}
Pos(d, o) == CHOOSE i \in 1..Len(order[d]) : order[d][i] = o

(* A stream head becomes resident if an SM slot is free. NCCL_LAUNCH_ORDER_IMPLICIT serializes a device's NCCL
   kernels in host launch order: a kernel starts only after every kernel launched before it on that device. *)
Reside(d, o) ==
  /\ o \in Heads(d) \ resident[d]
  /\ Cardinality(resident[d]) < Cap
  /\ ImplicitOrder => \A i \in 1..(Pos(d, o) - 1) : order[d][i] \in done
  /\ resident' = [resident EXCEPT ![d] = @ \cup {o}]
  /\ UNCHANGED <<issued, inbox, arrived, cliques, deferred, queue, order, done>>

Complete(o) ==
  /\ o \notin done
  /\ \A d \in Parts(o) : o \in resident[d]
  /\ done' = done \cup {o}
  /\ resident' = [d \in Devices |-> resident[d] \ {o}]
  /\ queue' = [d \in Devices |->
       IF d \in Parts(o) THEN [queue[d] EXCEPT ![Stream(o)] = Tail(@)] ELSE queue[d]]
  /\ UNCHANGED <<issued, inbox, arrived, cliques, deferred, order>>

Finished == done = OpIds /\ UNCHANGED vars

Next ==
  \/ \E w \in Workers, o \in OpIds : Deliver(w, o)
  \/ \E w \in Workers : Apply(w)
  \/ \E o \in OpIds : CliqueInit(o)
  \/ \E d \in Devices : ThreadLaunch(d)
  \/ \E d \in Devices, o \in OpIds : Reside(d, o)
  \/ \E o \in OpIds : Complete(o)
  \/ Finished

Spec == Init /\ [][Next]_vars

(* Every worker's inbox is a prefix of the one log (sequencer invariant I1). *)
LogPrefix == Sequenced => \A w \in Workers : \A i \in 1..Len(inbox[w]) : inbox[w][i] <= Cardinality(issued[w])

(* Per-device launch order is the log order restricted to that device (I1); P2P pairs match (I3). *)
DeviceOrder == Sequenced => \A d \in Devices : \A i, j \in 1..Len(order[d]) : i < j => order[d][i] < order[d][j]
=============================================================================
