"""Lab 1.4 — Non-blocking ring shift with computation overlap."""
import numpy as np
from mpi4py import MPI
from common import machine_seed, require_size
comm=MPI.COMM_WORLD; require_size(comm,8)
_,_,S=machine_seed(); r=comm.rank; p=comm.size
n=2_000_000
initial=np.full(n, (S%97)+r*0.5, dtype=np.float64)
def exchange(overlap):
    current=initial.copy()
    t0=MPI.Wtime()
    for _ in range(p):
        recv=np.empty_like(current)
        reqs=[comm.Irecv(recv, source=(r-1)%p, tag=44),
              comm.Isend(current, dest=(r+1)%p, tag=44)]
        if overlap:
            # Independent local work while the ring transfer progresses.
            a=np.arange(200_000,dtype=np.float64)
            _work=float(np.dot(a,a))
        MPI.Request.Waitall(reqs)
        current=recv
    return MPI.Wtime()-t0, current
to, out=exchange(True)
ts, out2=exchange(False)
assert np.array_equal(out,initial)
assert np.array_equal(out2,initial)
times=comm.gather((to,ts),root=0)
if r==0:
    print("rank | overlapped s | serialized s")
    for i,(a,b) in enumerate(times): print(i,a,b)
    print("mean overlap/serialized:",np.mean([x[0] for x in times]),np.mean([x[1] for x in times]))
