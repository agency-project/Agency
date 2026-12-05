# Configure image checkpoints

The checkpoint backend is image_commit. The [checkpoint architecture](../architecture/sandbox.md) defines capture/restore ordering.

## Configuration

No checkpoint-specific configuration is required. Checkpoints materialize an OCI image through the configured Docker/Podman runtime.

```python
from agency.configs.agconfig import agconfig, sandboxconfig

cfg = agconfig(sandboxconfig(
    backend="podman",
))
```

## Guarantees and exclusions

- External bind mounts/volumes remain external; tmpfs/process state is not durable filesystem content.
- Image-based checkpoints support portable Agent.save/export and sandbox/agent fork; credentials and external mount data must be supplied again on restore.

See [sandbox API](../api/sandboxes.md#checkpoint-backends) for exact calls.
