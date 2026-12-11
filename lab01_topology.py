"""Lab 1.1 — Process identity, oversubscription and pinning telemetry.

Run twice:
  mpirun --oversubscribe -np 6 python lab01_topology.py
  mpirun --oversubscribe --bind-to core -np 6 python lab01_topology.py

Parent PID values normally identify the MPI launcher or its process-management
daemon; they need not be identical across ranks. Affinity depends on the OS,
MPI implementation, container/cgroup limits and binding policy. Compare the
captured affinity sets from the two runs on the target host.
"""
import os, platform
from mpi4py import MPI
from common import machine_seed, require_size

comm = MPI.COMM_WORLD
require_size(comm, 6)
username, hostname, seed = machine_seed()
try:
    affinity = sorted(os.sched_getaffinity(0))
except (AttributeError, OSError):
    try:
        import psutil
        affinity = sorted(psutil.Process().cpu_affinity())
    except Exception:
        affinity = ["unavailable (install psutil on non-Linux systems)"]

record = dict(rank=comm.rank, pid=os.getpid(), ppid=os.getppid(),
              processor=MPI.Get_processor_name(), affinity=affinity)
records = comm.gather(record, root=0)
if comm.rank == 0:
    print(f"username={username} hostname={hostname} S={seed}")
    print("rank | pid | ppid | processor | affinity")
    for x in sorted(records, key=lambda z: z["rank"]):
        print(f'{x["rank"]:>4} | {x["pid"]:>6} | {x["ppid"]:>6} | '
              f'{x["processor"]} | {x["affinity"]}')
