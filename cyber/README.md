# Vulnerability-patching model

Design and plan: `docs/superpowers/`. Results so far: `RUNS.md`. Where benchmarks run: `RUNNERS.md`.

## Training gate on the Mac mini (M4 Pro, 64 GB)

```sh
brew install uv                      # once
git clone https://github.com/aviskaar/models && cd models
git checkout cyber-patch-model       # until the PR is merged
sh cyber/gate_train.sh /Volumes/<ssd>/cyber-data
```

The weights (about 31 GB) go to the SSD; the Python environment goes to `~/.cyber-venv`.
Close other large apps first. Send back the table it prints, or `gate/result.md` from that folder.
If it fails, the `train.log` and `server.log` beside it say why.
