"""Shared helpers for the MPI laboratory."""
import hashlib, getpass, socket, os
from mpi4py import MPI

def machine_seed():
    username = getpass.getuser()
    hostname = socket.gethostname()
    seed = int(hashlib.sha256(f"{username}@{hostname}".encode()).hexdigest()[:8], 16)
    return username, hostname, seed

def print_identity(comm=MPI.COMM_WORLD):
    username, hostname, seed = machine_seed()
    records = comm.gather((comm.rank, os.getpid(), os.getppid()), root=0)
    if comm.rank == 0:
        print(f"username={username} hostname={hostname} S={seed}")
        print("rank | pid | ppid")
        for row in sorted(records):
            print(*row, sep=" | ")
    return seed

def require_size(comm, expected):
    if comm.size != expected:
        if comm.rank == 0:
            raise SystemExit(f"Run with -np {expected}; received {comm.size}")
        raise SystemExit(2)
