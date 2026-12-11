"""Lab 3.2 — Five-dimensional Monte Carlo integral with independent streams.

Chunking bounds memory use while preserving 2,500,000 samples per rank.
The single Allreduce combines count, sum and sum-of-squares for pooled variance.
"""
import numpy as np
from mpi4py import MPI
from common import machine_seed, require_size
comm=MPI.COMM_WORLD; require_size(comm,8)
_,_,S=machine_seed(); rank=comm.rank
ss=np.random.SeedSequence(S).spawn(comm.size)[rank]
rng=np.random.default_rng(ss)
total=2_500_000; chunk=100_000
sum_x=0.0; sum_x2=0.0; done=0
while done<total:
    n=min(chunk,total-done)
    x=rng.random((n,5))
    f=np.exp(-np.sum(x*x,axis=1))*np.cos(x[:,0]*x[:,1]+x[:,2]-x[:,3]*x[:,4])
    sum_x+=float(np.sum(f,dtype=np.float64))
    sum_x2+=float(np.dot(f,f))
    done+=n
local=np.array([done,sum_x,sum_x2],dtype=np.float64)
global_stats=np.empty(3,dtype=np.float64)
comm.Allreduce(local,global_stats,op=MPI.SUM)
if rank==0:
    n=int(global_stats[0]); mean=global_stats[1]/n
    variance=(global_stats[2]-n*mean*mean)/(n-1)
    se=np.sqrt(max(variance,0.0)/n); z=2.5758293035489004
    print("spawn key:",ss.spawn_key)
    print(f"samples={n} estimate={mean:.12f}")
    print(f"pooled sample variance={variance:.12g}")
    print(f"99% CI=({mean-z*se:.12f}, {mean+z*se:.12f})")
