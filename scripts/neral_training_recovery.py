"""CPU-only recovery primitives. Never launch, stop, or authorize a service."""
from pathlib import Path
import tempfile


def new_recovery_log_dir(output):
    """Allocate exclusive logs per attempt without touching an earlier receipt."""
    output = Path(output)
    if output.is_symlink() or not output.is_dir():
        raise ValueError("Recovery log root must be a real existing directory")
    return Path(tempfile.mkdtemp(prefix="stable-recovery-", dir=output))


def should_attempt_recovery(health_status, previous_attempted):
    """An unconfirmed prior launch requires local review, not another launch."""
    if type(previous_attempted) is not bool:
        raise ValueError("Explicit recovery-attempt state required")
    return health_status != 200 and not previous_attempted
