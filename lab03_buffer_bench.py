"""Lab 1.3 — Pickle serialization versus direct buffer protocol."""
import numpy as np
from mpi4py import MPI
from common import machine_seed, require_size
comm = MPI.COMM_WORLD
require_size(comm, 4)
_, _, S = machine_seed()
shape = (4096, 4096)
if comm.rank == 0:
    rng = np.random.default_rng(S)
    matrix = rng.random(shape, dtype=np.float64)
else:
    matrix = None

def timed_lower():
    comm.Barrier(); t0 = MPI.Wtime()
    obj = comm.bcast(matrix if comm.rank == 0 else None, root=0)
    comm.Barrier()
    return MPI.Wtime()-t0, obj

def timed_upper():
    buf = matrix if comm.rank == 0 else np.empty(shape, dtype=np.float64)
    comm.Barrier(); t0 = MPI.Wtime()
    comm.Bcast(buf, root=0)
    comm.Barrier()
    return MPI.Wtime()-t0, buf

for _ in range(2):
    timed_lower(); timed_upper()
lower, upper = [], []
for _ in range(15):
    t, _obj = timed_lower(); lower.append(t)
    t, _buf = timed_upper(); upper.append(t)
if comm.rank == 0:
    print("method | mean seconds | median seconds")
    print(f"bcast | {np.mean(lower):.6f} | {np.median(lower):.6f}")
    print(f"Bcast | {np.mean(upper):.6f} | {np.median(upper):.6f}")
    print("Bcast speed ratio:", np.mean(lower)/np.mean(upper))
# A[:, ::2] is strided/non-contiguous in C order; MPI buffer collectives
# generally require contiguous storage and should reject it.
# Every rank constructs a genuinely non-contiguous view. mpi4py detects
# the invalid buffer locally before entering the collective, so all ranks
# raise the same layout error instead of some ranks blocking in Bcast.
if comm.rank == 0:
    slice_view = matrix[:, ::2]
else:
    backing = np.empty((4096, 4096), dtype=np.float64)
    slice_view = backing[:, ::2]

try:
    comm.Bcast(slice_view, root=0)
    if comm.rank == 0:
        print("This MPI build accepted the non-contiguous view.")
except (BufferError, ValueError, TypeError) as exc:
    print(f"rank={comm.rank} expected non-contiguous-buffer failure: {exc}",
          flush=True)

# Now every rank enters the same valid collective with contiguous buffers.
contig = (np.ascontiguousarray(slice_view) if comm.rank == 0
          else np.empty((4096, 2048), dtype=np.float64))
comm.Bcast(contig, root=0)
assert contig.flags.c_contiguous
if comm.rank == 0:
    print("Contiguous Bcast after layout-error demonstration: PASS")
