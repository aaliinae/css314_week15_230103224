"""Lab 2.2 — Correct uneven Scatterv/Gatherv for arbitrary L and P."""
import numpy as np
from mpi4py import MPI
from common import machine_seed
comm=MPI.COMM_WORLD; rank=comm.rank; size=comm.size
_,_,S=machine_seed()
L=1000+(S%313)
base,rem=divmod(L,size)
counts=np.array([base+(i<rem) for i in range(size)],dtype=np.int32)
displs=np.zeros(size,dtype=np.int32)
displs[1:]=np.cumsum(counts[:-1])
if rank==0:
    global_arr=np.linspace(0.0,1.0,L,dtype=np.float64)
    out=np.empty(L,dtype=np.float64)
else:
    global_arr=None; out=None
local=np.empty(int(counts[rank]),dtype=np.float64)
comm.Scatterv([global_arr,counts,displs,MPI.DOUBLE] if rank==0 else None,
              local,root=0)
local=np.sin(local)+rank
comm.Gatherv(local,[out,counts,displs,MPI.DOUBLE] if rank==0 else None,root=0)
if rank==0:
    reference=np.empty(L,dtype=np.float64)
    for r in range(size):
        start=int(displs[r]); stop=start+int(counts[r])
        reference[start:stop]=np.sin(global_arr[start:stop])+r
    assert np.array_equal(out,reference)
    print(f"L={L} P={size} counts={counts.tolist()} displs={displs.tolist()}")
    print("zero-tolerance serial reference: PASS")
