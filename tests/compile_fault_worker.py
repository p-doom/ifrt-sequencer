"""Worker whose compile fails on process 1 only, as a broken toolchain on one host would."""
import argparse

import jax

from ifrt_sequencer import wire
from ifrt_sequencer import worker as w


class CompileFaultWorker(w.Worker):
    def op_compile(self, seq, payload, *args):
        if self.index == 1:
            raise RuntimeError("injected compile failure")
        super().op_compile(seq, payload, *args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sequencer", required=True)
    jax.distributed.initialize()
    conn = wire.Conn(parser.parse_args().sequencer)
    conn.send(w.hello())
    CompileFaultWorker(conn).run()
