"""Worker that sleeps a random 0-2 ms before applying each log entry, so workers drift apart in time."""
import argparse
import random
import time

import jax

from ifrt_sequencer import wire
from ifrt_sequencer import worker as w


class JitterWorker(w.Worker):
    def op_exec(self, seq, payload, *args):
        time.sleep(self.rng.random() * 0.002)
        super().op_exec(seq, payload, *args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sequencer", required=True)
    jax.distributed.initialize()
    conn = wire.Conn(parser.parse_args().sequencer)
    conn.send(("hello", jax.process_index(), [d.id for d in jax.local_devices()],
               w.device_table() if jax.process_index() == 0 else None))
    worker = JitterWorker(conn)
    worker.rng = random.Random(jax.process_index())
    worker.run()
