# Upstream candidates found while benchmarking galaxy sampling

Problems in other codes met while building and running them for [the galaxy-sampling landscape](galaxies.md). Nothing has been filed upstream.

## CoLoRe (`damonge/CoLoRe`, commit `7dc1ac8`)

**The build without MPI fails.** With `USE_MPI = no` in the `Makefile`, `src/beaming.c` does not compile: line 461 prints the timers `t_ring_mpi` and `t_ring_copy`, which are declared (line 277) only inside `#ifdef _HAVE_MPI`.

```
src/beaming.c:461:131: error: 't_ring_copy' undeclared (first use in this function)
```

Fix used here: move `static double t_ring_mpi=0,t_ring_copy=0;` above the `#ifdef _HAVE_MPI`. The OpenMP-only build then compiles and runs (`USE_OMP = yes`, single precision).

## FLASK (`hsxavier/flask`, commit `5245d15`)

**A `CL_PREFIX` shorter than four characters aborts the run.** `ClProcessing.cpp` line 142 tests `prefix.substr(prefix.length()-4,4) == ".dat"` to tell a prefix from a single file; for a prefix of three characters (`cl-`) `length()-4` wraps around and `std::string::substr` throws `std::out_of_range` (`__pos (which is 18446744073709551615) > this->size() (which is 3)`). The same test appears at lines 376, 679, 715 and 730. Workaround: a longer prefix.

**The default `Makefile` compiles without optimisation** (`COMP = g++`, no `-O` flag). The benchmark here builds FLASK with `g++ -O3 -march=x86-64-v3`; the distributed default would be slower than the numbers reported.
