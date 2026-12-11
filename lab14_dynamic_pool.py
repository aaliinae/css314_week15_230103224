"""Lab 4.4 — Master/worker dynamic task pool with poison-pill termination."""
import math, time
from mpi4py import MPI
from common import machine_seed, require_size
comm=MPI.COMM_WORLD; require_size(comm,6)
_,_,S=machine_seed(); rank=comm.rank
TAG_WORK=1; TAG_STOP=2; TAG_RESULT=3
def factor_task(n):
    t0=time.perf_counter()
    if n%2==0: prime=(n==2)
    else:
        prime=True
        d=3
        while d*d<=n:
            if n%d==0:
                prime=False; break
            d+=2
    return (n,prime,time.perf_counter()-t0)
if rank==0:
    tasks=[10**12+(S%10**6)+t*9973 for t in range(64)]
    start=time.perf_counter()
    # Serial baseline on the same scheduler process.
    serial=[factor_task(n) for n in tasks]
    serial_time=time.perf_counter()-start
    start=time.perf_counter()
    next_task=0; completed=0; worker_stats={r:[0,0.0] for r in range(1,6)}
    for w in range(1,6):
        comm.send(tasks[next_task],dest=w,tag=TAG_WORK); next_task+=1
    while completed<len(tasks):
        st=MPI.Status()
        comm.Probe(source=MPI.ANY_SOURCE,tag=TAG_RESULT,status=st)
        w=st.Get_source()
        n,prime,elapsed=comm.recv(source=w,tag=TAG_RESULT)
        worker_stats[w][0]+=1; worker_stats[w][1]+=elapsed
        completed+=1
        if next_task<len(tasks):
            comm.send(tasks[next_task],dest=w,tag=TAG_WORK); next_task+=1
        else:
            comm.send(None,dest=w,tag=TAG_STOP)
    parallel_time=time.perf_counter()-start
    print("worker | tasks | busy CPU seconds")
    for w,v in worker_stats.items(): print(w,*v)
    print(f"serial baseline={serial_time:.4f}s dynamic pool={parallel_time:.4f}s "
          f"speedup={serial_time/parallel_time:.3f}x")
else:
    while True:
        st=MPI.Status()
        task=comm.recv(source=0,tag=MPI.ANY_TAG,status=st)
        if st.Get_tag()==TAG_STOP: break
        result=factor_task(task)
        comm.send(result,dest=0,tag=TAG_RESULT)
