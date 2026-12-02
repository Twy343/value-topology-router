# Insomnia environment record

Status: **not inspected**. No package versions or Slurm settings in this repository have been validated on the cluster.

## Discovery checklist

Record observations and commands in this document. Inspect metadata on the controller host; perform substantial CPU checks and all GPU checks through Slurm.

- Applicable cluster usage rules and allowed controller host.
- Account, partition, GPU types, CPU/RAM limits, walltime, and preemption/requeue behavior.
- Storage paths, block/inode quota usage, available capacity, and persistence of node-local paths.
- Existing readable model caches; avoid duplicate downloads and global cache changes.
- Available Python versions/modules and project environment path.
- GPU model, memory, driver, PyTorch CUDA build, and selected vLLM version inside the actual allocation.
- Outbound access needed for model/dataset downloads and dependencies.

## Installation record

To be filled by Codex after discovery:

- Environment creation command and location:
- Exact installation commands:
- Dependency lock/version inventory path:
- Model ID, revision, cache path, and downloaded footprint:
- Dataset ID, revision, and cache path:
- Compatible runtime documentation consulted:

Do not blindly install the newest vLLM into an existing environment. Verify binary compatibility with the compute-node driver and selected PyTorch stack. Record how to activate the environment in a non-interactive Slurm job.

## Validation record

To be filled from measured runs:

- Smoke job ID, source revision, and resolved configuration:
- Import, model-load, and warmup times:
- Short generation and answer-checking result:
- Representation extraction method and measured overhead:
- Peak GPU memory and context/batch settings:
- Slurm allocation charge and ledger reconciliation:
- Persistent output locations and resume command:

For slow filesystem startup, preserve evidence and diagnose before repeating allocations. Do not carry forward an arbitrary import-time threshold from another project. Avoid staging whole caches to local storage without checking footprint and copy time.
