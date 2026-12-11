"""Lab 4.3 — Collective shared-file output with MPI file views."""
import os
import numpy as np
from mpi4py import MPI
from common import machine_seed, require_size
comm=MPI.COMM_WORLD; require_size(comm,4)
_,_,S=machine_seed(); rank=comm.rank
n=25_000
local=np.arange(n,dtype=np.int64)+S+rank*100_000
path=f"output_{S}.bin"
fh=MPI.File.Open(comm,path,MPI.MODE_CREATE|MPI.MODE_WRONLY)
fh.Set_size(comm.size*n*8)
fh.Set_view(disp=rank*n*8,etype=MPI.INT64_T,filetype=MPI.INT64_T)
fh.Write_all(local)
fh.Sync(); fh.Close()
comm.Barrier()
if rank==0:
    data=np.fromfile(path,dtype=np.int64)
    expected=np.concatenate([np.arange(n,dtype=np.int64)+S+r*100_000 for r in range(4)])
    assert data.size==100_000 and np.array_equal(data,expected)
    assert np.all(np.diff(data)>0)
    print(f"{path}: {data.size} contiguous ordered int64 values verified")
    os.remove(path)
