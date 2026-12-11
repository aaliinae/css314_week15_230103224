"""Lab 3.1 — Custom associative/commutative top-12 unique reduction."""
import numpy as np
from mpi4py import MPI
from common import machine_seed, require_size
comm=MPI.COMM_WORLD; require_size(comm,6)
_,_,S=machine_seed(); rank=comm.rank; K=12
rng=np.random.default_rng(S+rank*7919)
values=rng.random(50_000)
local=np.sort(np.unique(values))[-K:]
if local.size<K: local=np.pad(local,(K-local.size,K-local.size),constant_values=-np.inf)
def merge_top12(invec,inoutvec,datatype):
    a=np.frombuffer(invec,dtype=np.float64,count=K)
    b=np.frombuffer(inoutvec,dtype=np.float64,count=K)
    merged=np.unique(np.concatenate((a,b)))
    top=np.sort(merged)[-K:]
    if top.size<K: top=np.pad(top,(K-top.size,K-top.size),constant_values=-np.inf)
    b[:]=top
op=MPI.Op.Create(merge_top12,commute=True)
result=np.empty(K,dtype=np.float64) if rank==0 else None
comm.Reduce([local,MPI.DOUBLE],[result,MPI.DOUBLE] if rank==0 else None,op=op,root=0)
if rank==0:
    # Deterministic central reference generated from each rank's independent stream.
    all_values=[]
    for r in range(comm.size):
        rr=np.random.default_rng(S+r*7919)
        all_values.append(rr.random(50_000))
    reference=np.sort(np.unique(np.concatenate(all_values)))[-K:]
    assert np.array_equal(result,reference)
    print("distributed top-12:",result)
    print("central top-12:",reference)
    print("top-12 verification: PASS")
op.Free()
