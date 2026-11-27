"""Sequencer-bypass control: each worker applies runs of `exec` entries in its own random order, as independent
controllers would. Programs whose collectives share devices must then deadlock (and the watchdog must fire)."""
import argparse
import random

import jax

from ifrt_sequencer import wire
from ifrt_sequencer import worker as w

WINDOW = 8


class ReorderingWorker(w.Worker):
    def run(self):
        import threading
        for target in (self.read_loop, self.heartbeat_loop, self.completion_loop):
            threading.Thread(target=target, daemon=True).start()
        rng = random.Random(self.index)
        held = []
        while True:
            entry = self.inbox.get()
            if entry[1] == "exec" and len(held) < WINDOW:
                held.append(entry)
                if len(held) < WINDOW:
                    continue
            if entry[1] != "exec":
                held.append(entry)
            batch, tail = (held[:-1], held[-1:]) if held[-1][1] != "exec" else (held, [])
            rng.shuffle(batch)
            for seq, op, args, payload in batch + tail:
                self.applying = seq
                getattr(self, "op_" + op)(seq, payload, *args)
                self.applied = max(self.applied, seq)
            held = []


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sequencer", required=True)
    jax.distributed.initialize()
    conn = wire.Conn(parser.parse_args().sequencer)
    conn.send(("hello", jax.process_index(), [d.id for d in jax.local_devices()],
               w.device_table() if jax.process_index() == 0 else None))
    ReorderingWorker(conn).run()
