# Where the benchmarks run

Gate run 2026-12-18 on the M5 Pro, OrbStack 2.2.5.

| Benchmark | Under x86 emulation on Apple Silicon |
|-----------|--------------------------------------|
| SEC-bench | **Works** on the one case tried (`njs.cve-2022-32414`, AddressSanitizer), 3 of 3 runs |
| AutoPatchBench | **Cannot work.** Its differential check drives LLDB, and LLDB cannot stop at a breakpoint under emulation |

**Outcome: the gate fails. AutoPatchBench needs a real x86 Linux machine.** It is the headline
metric. The same emulation is used on the M4 Pro.

The LLDB test, run in an isolated and in a non-isolated `amd64` machine with the same result:

```sh
printf "int f(int x){ return x+1; }\nint main(){ return f(1)-2; }\n" > t.c
gcc -g -O0 t.c -o t
lldb -b -o "breakpoint set -n f" -o run -o "frame variable" -o continue ./t
# expected: stops in f. got: SIGSEGV at frame #0: 0xffffffffffffffff
```

Not tried: AutoPatchBench image builds, a MemorySanitizer case, the 600 s fuzz time.

## SEC-bench setup that worked

```sh
orb create --arch amd64 --isolated --cpus 10 --memory 16G --disk 100G ubuntu:noble cyber-x86
# inside, as root (`orb -m cyber-x86 -u root`):
apt-get update && apt-get install -y docker.io fuse-overlayfs
echo '{"features":{"containerd-snapshotter":false},"storage-driver":"fuse-overlayfs","exec-opts":["native.cgroupdriver=cgroupfs"]}' > /etc/docker/daemon.json
reboot   # or `orb restart cyber-x86`; a plain service restart left the old daemon running
```

`--isolated` keeps the Mac's files out of the machine. Without those three Docker settings, layer
extraction or container start fails.

Per case (about 30 s each; `secb repro` needs `secb build` first):

```sh
I=hwiwonlee/secb.eval.x86_64.njs.cve-2022-32414
docker run --rm --network none $I sh -c 'secb build && secb repro'          # sanitizer report
docker run --rm --network none -v $PWD/njs.patch:/testcase/model_patch.diff:ro $I \
  sh -c 'secb patch && secb build && secb repro'                            # clean
```

`njs.patch` is the `patch` field of that dataset row.
