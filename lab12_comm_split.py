"""Lab 4.2 — Communicator splitting and leader intercommunicator exchange."""
import numpy as np
from mpi4py import MPI
from common import machine_seed, require_size
world=MPI.COMM_WORLD; require_size(world,8)
_,_,S=machine_seed(); wr=world.rank
color=wr%2
sub=world.Split(color,key=wr)
shm=world.Split_type(MPI.COMM_TYPE_SHARED,key=wr)
sr=sub.rank; shm_rank=shm.rank
rng=np.random.default_rng(S+wr)
vec=rng.random(500)
prefix=np.empty_like(vec)
sub.Exscan(vec,prefix,op=MPI.SUM)
if sr==0: prefix.fill(0.0)
local_total=float(np.sum(vec))
group_total=sub.allreduce(local_total,op=MPI.SUM)
# All members participate in intercommunicator creation; only local leaders
# exchange group totals, then broadcast the peer total inside each subgroup.
inter=sub.Create_intercomm(0,world,1-color,tag=91)
peer_total=None
if sr==0:
    peer_total=inter.sendrecv(group_total,dest=0,sendtag=92,
                              source=0,recvtag=92)
peer_total=sub.bcast(peer_total,root=0)
checksum=group_total+peer_total
rows=world.gather((wr,color,sr,shm_rank,checksum),root=0)
if wr==0:
    print("world_rank | color | sub_rank | shm_rank | inter-group checksum")
    for row in sorted(rows): print(*row,sep=" | ")
inter.Free(); shm.Free(); sub.Free()
