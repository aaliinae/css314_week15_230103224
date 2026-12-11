"""Lab 2.1 — Wildcard tag collision and phase reconstruction."""
from mpi4py import MPI
from common import machine_seed, require_size
comm=MPI.COMM_WORLD; require_size(comm,5)
_,_,S=machine_seed(); rank=comm.rank
inversions=0; trials=20
for trial in range(trials):
    if rank==0:
        seen=[]
        for _ in range(8):
            st=MPI.Status()
            value=comm.recv(source=MPI.ANY_SOURCE,tag=MPI.ANY_TAG,status=st)
            seen.append((st.Get_source(),st.Get_tag(),value))
        # Cross-worker phase inversion: phase 2 from one worker was observed
        # before phase 1 from a different worker.
        phase1_positions={src:i for i,(src,tag,_) in enumerate(seen) if tag==1}
        if any(tag==2 and any(pos>i for pos in phase1_positions.values())
               for i,(src,tag,_) in enumerate(seen)):
            inversions+=1
    else:
        comm.send(S+rank*100+1,dest=0,tag=1)
        comm.send(S+rank*100+2,dest=0,tag=2)
    comm.Barrier()
if rank==0:
    print(f"20-run cross-worker phase inversion frequency={inversions}/{trials}")
# Correct version: explicit phase tags and probe; workers may arrive in any
# order within a phase, but phase 2 is not consumed until phase 1 is complete.
if rank==0:
    reconstructed={}
    for phase in (1,2):
        phase_values={}
        for _ in range(4):
            st=MPI.Status()
            comm.probe(source=MPI.ANY_SOURCE,tag=phase,status=st)
            src=st.Get_source()
            phase_values[src]=comm.recv(source=src,tag=phase)
        reconstructed[phase]=phase_values
    assert all(reconstructed[1][w]+1==reconstructed[2][w] for w in range(1,5))
    print("deterministic phase reconstruction verified")
else:
    comm.send(S+rank*100+1,dest=0,tag=1)
    comm.send(S+rank*100+2,dest=0,tag=2)
