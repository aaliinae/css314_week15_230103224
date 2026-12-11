"""Lab 1.2 — Eager threshold probe and Sendrecv repair.

Controller mode (recommended): python lab02_eager_probe.py
It launches isolated two-rank trials with a 2-second timeout. A timed-out
trial is evidence of a blocking-send deadlock for that MPI/runtime setup.
The exact boundary is implementation-, transport- and configuration-specific.
"""
import os, sys, subprocess, hashlib
import numpy as np
from mpi4py import MPI
from common import machine_seed

def worker(n):
    comm = MPI.COMM_WORLD
    rank = comm.rank
    sendbuf = np.full(n, rank + 1, dtype=np.int64)
    recvbuf = np.empty_like(sendbuf)
    peer = 1 - rank
    # Deliberately unsafe experiment: both ranks Send before either Recv.
    comm.Send(sendbuf, dest=peer, tag=10)
    comm.Recv(recvbuf, source=peer, tag=10)
    print(f"rank={rank} unsafe exchange completed N={n}", flush=True)

def repaired():
    comm = MPI.COMM_WORLD
    rank = comm.rank
    _, _, seed = machine_seed()
    sendbuf = np.arange(4096, dtype=np.int64) + seed + rank
    recvbuf = np.empty_like(sendbuf)
    comm.Sendrecv(sendbuf, dest=1-rank, sendtag=20,
                  recvbuf=recvbuf, source=1-rank, recvtag=20)
    digest = hashlib.sha256(recvbuf.tobytes()).hexdigest()
    expected = np.arange(4096, dtype=np.int64) + seed + (1-rank)
    assert np.array_equal(recvbuf, expected)
    print(f"rank={rank} Sendrecv SHA256={digest} verified", flush=True)

if __name__ == "__main__":
    if "--worker" in sys.argv:
        worker(int(sys.argv[sys.argv.index("--worker")+1]))
    elif "--repair" in sys.argv:
        if MPI.COMM_WORLD.size != 2:
            raise SystemExit("Run repair with mpirun -np 2 ... --repair")
        repaired()
    else:
        _, _, seed = machine_seed()
        print(f"seed={seed}; probing powers N=2^k, k=4..20")
        results = []
        for k in range(4, 21):
            n = 2**k
            cmd = ["mpirun", "--oversubscribe", "-np", "2", sys.executable,
                   os.path.abspath(__file__), "--worker", str(n)]
            try:
                p = subprocess.run(cmd, capture_output=True, text=True, timeout=2)
                status = "completed" if p.returncode == 0 else f"failed({p.returncode})"
            except subprocess.TimeoutExpired:
                status = "timeout/deadlock"
            results.append((n, n*8, status))
            print(f"N={n:>7} bytes={n*8:>8} result={status}")
            if status == "timeout/deadlock":
                break
        dead = next((b for _, b, s in results if s == "timeout/deadlock"), None)
        print("first observed deadlock payload bytes:", dead if dead is not None else "not observed")
        print("Repair: mpirun --oversubscribe -np 2 python lab02_eager_probe.py --repair")
