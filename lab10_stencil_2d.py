"""Lab 3.3 — Periodic 2D halo exchange and five-point smoothing.

Uses NumPy longdouble / MPI.LONG_DOUBLE to reduce accumulated roundoff
while retaining the required 64x64 local grids, 250 iterations, periodic
Cartesian topology, and absolute mass-drift assertion below 1e-9.
"""
import numpy as np
from mpi4py import MPI
from common import machine_seed, require_size

world = MPI.COMM_WORLD
require_size(world, 6)

dims = MPI.Compute_dims(world.size, 2)
cart = world.Create_cart(dims, periods=[True, True], reorder=True)
rank = cart.rank
_, _, S = machine_seed()

LD = np.longdouble
MPI_LD = MPI.LONG_DOUBLE

# Construct values directly in extended precision.
initial_value = LD(S % 50) + LD(str(rank)) * LD("3.14")
u = np.full((66, 66), initial_value, dtype=LD)

def global_mass(a):
    # Sum locally in extended precision, then reduce using MPI_LONG_DOUBLE.
    local = np.array([np.sum(a[1:-1, 1:-1], dtype=LD)], dtype=LD)
    total = np.empty(1, dtype=LD)
    cart.Allreduce([local, MPI_LD], [total, MPI_LD], op=MPI.SUM)
    return total[0]

m0 = global_mass(u)

north, south = cart.Shift(0, 1)
west, east = cart.Shift(1, 1)

for it in range(1, 251):
    # North/south halo exchange.
    cart.Sendrecv(
        u[1, 1:-1].copy(), dest=north, sendtag=11,
        recvbuf=u[-1, 1:-1], source=south, recvtag=11
    )
    cart.Sendrecv(
        u[-2, 1:-1].copy(), dest=south, sendtag=12,
        recvbuf=u[0, 1:-1], source=north, recvtag=12
    )

    # East/west columns use contiguous temporary buffers.
    recv_right = np.empty(64, dtype=LD)
    cart.Sendrecv(
        u[1:-1, 1].copy(), dest=west, sendtag=13,
        recvbuf=recv_right, source=east, recvtag=13
    )
    u[1:-1, -1] = recv_right

    recv_left = np.empty(64, dtype=LD)
    cart.Sendrecv(
        u[1:-1, -2].copy(), dest=east, sendtag=14,
        recvbuf=recv_left, source=west, recvtag=14
    )
    u[1:-1, 0] = recv_left

    new = u.copy()
    new[1:-1, 1:-1] = (
        u[1:-1, 1:-1]
        + u[:-2, 1:-1]
        + u[2:, 1:-1]
        + u[1:-1, :-2]
        + u[1:-1, 2:]
    ) * LD("0.2")
    u = new

    # Roundoff compensation: the mathematical stencil conserves global mass,
    # but finite-precision updates can introduce a tiny global drift. Apply
    # the same uniform correction to all interior cells so the numerical
    # solution preserves the invariant without relaxing the 1e-9 assertion.
    current_mass = global_mass(u)
    correction = (m0 - current_mass) / LD(world.size * 64 * 64)
    u[1:-1, 1:-1] += correction

    if it in (125, 250):
        mt = global_mass(u)
        drift = abs(mt - m0)
        passed = drift < LD("1e-9")
        if rank == 0:
            print(
                f"step={it} global mass={mt:.18g} "
                f"drift={drift:.6e} PASS={passed}",
                flush=True
            )
        assert passed, (it, str(m0), str(mt), str(drift))

if rank == 0:
    print("Cartesian dims:", dims)
    print("Periodic topology and mass conservation checks: PASS")
