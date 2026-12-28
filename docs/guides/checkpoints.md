# Configure image checkpoints

The checkpoint backend is image_commit. The [checkpoint architecture](../architecture/sandbox.md) defines capture/restore ordering.

## Configuration

No checkpoint-specific configuration is required. Docker, including Docker Desktop, and Podman capture filesystem state as an image. Chroot uses filesystem snapshots. Docker Desktop flattens layers through Docker export/import when needed because its layer store lives in the VM.

```python
from agency.configs.agconfig import agconfig, sandboxconfig

cfg = agconfig(sandboxconfig(
    backend="podman",
))
```

## Guarantees and exclusions

- Host execution uses live files. Checkpoint and restore requests on that backend raise a capability error.
- Bind mounts and volumes remain external. A checkpoint stores the sandbox filesystem and leaves out live process state and tmpfs.
- Image-based checkpoints support portable Agent.save/export and sandbox/agent fork; credentials and external mount data must be supplied again on restore.

See [sandbox API](../api/sandboxes.md#checkpoint-backends) for exact calls.
