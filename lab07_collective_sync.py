"""Lab 2.3 — Collective divergence and synchronized termination."""
import numpy as np
from mpi4py import MPI
from common import machine_seed, require_size
comm=MPI.COMM_WORLD; require_size(comm,4)
_,_,S=machine_seed(); rank=comm.rank
local_exit=None
for it in range(1,500):
    res=abs(np.sin(S+rank*it))
    if res<0.05:
        local_exit=it
        break
exits=comm.gather(local_exit,root=0)
if rank==0:
    valid=[x for x in exits if x is not None]
    print("first local exit iteration:",min(valid) if valid else "none before 500")
    print("per-rank first exits:",exits)
# Correct collective protocol: every rank participates in every reduction.
for it in range(1,500):
    res=float(abs(np.sin(S+rank*it)))
    global_max=comm.allreduce(res,op=MPI.MAX)
    all_converged=comm.allreduce(res<0.05,op=MPI.LAND)
    if all_converged:
        break
else:
    it=500
if rank==0:
    print(f"synchronized iterations={it}; global residual={global_max:.12g}; "
          f"converged={all_converged}")
