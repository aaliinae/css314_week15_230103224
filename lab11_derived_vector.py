"""Lab 4.1 — Zero-copy strided column using an MPI vector datatype."""
import numpy as np
from mpi4py import MPI
from common import machine_seed, require_size
comm=MPI.COMM_WORLD; require_size(comm,2)
_,_,S=machine_seed(); c=S%1000
if comm.rank==0:
    rng=np.random.default_rng(S)
    matrix=rng.random((1000,1000),dtype=np.float64)
    expected=matrix[:,c].copy()  # Reference only; send uses derived datatype.
    dtype=MPI.DOUBLE.Create_vector(1000,1,1000); dtype.Commit()
    # Shift the datatype's starting address to matrix[0, c] without making
    # a NumPy column slice or temporary copy.
    start_address = MPI.Get_address(matrix) + c * matrix.itemsize
    column_origin = MPI.memory.fromaddress(start_address,
                                           matrix.nbytes - c * matrix.itemsize)
    comm.Send([column_origin,1,dtype],dest=1,tag=51)
    dtype.Free()
else:
    received=np.empty(1000,dtype=np.float64)
    comm.Recv(received,source=0,tag=51)
    # Reconstruct reference deterministically for bit-for-bit validation.
    rng=np.random.default_rng(S)
    matrix=rng.random((1000,1000),dtype=np.float64)
    assert np.array_equal(received,matrix[:,c])
    print(f"column={c}; bit-for-bit derived datatype transfer: PASS")
