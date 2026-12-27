"""
Docker test utilities for container management.

Provides utilities for:
1. Generating unique ports per test module to avoid conflicts
2. Waiting for Docker containers to be fully removed before proceeding
3. Pulling an image ahead of the container start that needs it
"""

import hashlib
import subprocess
import time
from typing import Tuple

from tests.utils.async_polling import simulate_processing_delay, wait_for_vespa_indexing


def _port_is_free(port: int) -> bool:
    """True if ``port`` can be bound right now (i.e. nothing holds it)."""
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind(("0.0.0.0", port))
            return True
        except OSError:
            return False


def generate_unique_ports(
    module_name: str, base_http_port: int = 40000
) -> Tuple[int, int]:
    """
    Return a free ``(http_port, config_port)`` pair for a Vespa test container.

    ``config_port`` is always ``http_port + 10991`` (the standard Vespa offset
    some callers re-derive), and BOTH ports are probed as actually-bindable
    before being returned — so a leftover container from a crashed prior run
    or a concurrent session can't cause an ``address already in use`` bind
    failure. ``http_port`` stays in ``[base_http_port, 54544]`` so the derived
    ``config_port`` stays under 65535.

    The probe releases the ports before returning, so another process can
    take them before a container binds them: start containers through
    :func:`start_docker_container_with_port_retry`, which allocates when the
    container starts and retries a bind conflict on a fresh pair, rather than
    caching a pair ahead of time. Falls back to a deterministic
    module_name+PID hash if no free pair is found after probing (e.g. a
    sandbox where bind probing is unreliable).

    Args:
        module_name: Test module name (e.g., __name__ from the test file)
        base_http_port: Lowest HTTP port to consider (default: 40000)

    Returns:
        Tuple of (http_port, config_port).
    """
    import os
    import random

    for _ in range(200):
        http_port = random.randint(base_http_port, 54544)
        config_port = http_port + 10991
        if _port_is_free(http_port) and _port_is_free(config_port):
            return http_port, config_port

    # Fallback: deterministic hash (original behaviour) when probing fails.
    seed = f"{module_name}:{os.getpid()}"
    port_hash = int(hashlib.md5(seed.encode()).hexdigest()[:8], 16)
    http_port = base_http_port + (port_hash % 14544)
    return http_port, http_port + 10991


IMAGE_PULL_ATTEMPTS = 3
IMAGE_PULL_ATTEMPT_TIMEOUT_S = 300


def ensure_docker_image(
    image: str,
    *,
    attempts: int = IMAGE_PULL_ATTEMPTS,
    attempt_timeout_s: float = IMAGE_PULL_ATTEMPT_TIMEOUT_S,
) -> None:
    """Pull ``image`` unless the host already holds it.

    A ``docker run`` of an absent image pulls it inside the start's own
    timeout, so a slow registry fails a start sized for a local image. Callers
    pull here first, under a budget sized for a download, and raise with every
    attempt's outcome when the registry never delivers.
    """
    if attempts < 1:
        raise ValueError("attempts must be at least 1")

    held = subprocess.run(
        ["docker", "image", "inspect", "--format", "{{.Id}}", image],
        capture_output=True,
        text=True,
        timeout=30,
    )
    if held.returncode == 0:
        return

    outcomes = []
    for _ in range(attempts):
        try:
            pulled = subprocess.run(
                ["docker", "pull", "--quiet", image],
                capture_output=True,
                text=True,
                timeout=attempt_timeout_s,
            )
        except subprocess.TimeoutExpired:
            outcomes.append(f"timed out after {attempt_timeout_s:g}s")
            continue
        if pulled.returncode == 0:
            return
        outcomes.append(
            f"exited {pulled.returncode}: {' '.join(pulled.stderr.split())}"
        )
    raise RuntimeError(
        f"docker pull {image} failed {len(outcomes)} times: " + "; ".join(outcomes)
    )


def start_docker_container_with_port_retry(
    module_name: str,
    *,
    name_prefix: str,
    image: str,
    container_ports: Tuple[int, int],
    extra_run_args: list[str] | None = None,
    container_command: list[str] | None = None,
    max_attempts: int = 5,
) -> Tuple[str, int, int]:
    """Start a two-port Docker container, retrying allocation races.

    Port probing and ``docker run`` cannot be atomic: another process may bind
    a candidate after :func:`generate_unique_ports` releases its probe socket.
    A failed start removes the container it created. Only Docker's
    allocation-conflict errors are retried; invalid options and daemon failures
    raise immediately with their stderr. The image is pulled before the first
    start, outside the start's own timeout.
    """
    import os
    import threading

    if max_attempts < 1:
        raise ValueError("max_attempts must be at least 1")

    container_http_port, container_config_port = container_ports
    allocation_markers = (
        "address already in use",
        "port is already allocated",
        "bind for 0.0.0.0",
    )
    last_error = ""
    ensure_docker_image(image)

    for attempt in range(1, max_attempts + 1):
        http_port, config_port = generate_unique_ports(module_name)
        container_name = (
            f"{name_prefix}-{os.getpid()}-{threading.get_ident()}-{http_port}"
        )
        command = [
            "docker",
            "run",
            "-d",
            "--name",
            container_name,
            *(extra_run_args or []),
            "-p",
            f"{http_port}:{container_http_port}",
            "-p",
            f"{config_port}:{container_config_port}",
            image,
            *(container_command or []),
        ]
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=60,
        )
        if result.returncode == 0:
            return container_name, http_port, config_port

        last_error = " ".join(result.stderr.split())
        # Docker creates the container before binding its ports or devices,
        # so a failed start can leave it behind.
        subprocess.run(
            ["docker", "rm", "-f", container_name],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if not any(marker in last_error.lower() for marker in allocation_markers):
            raise RuntimeError(
                f"Docker container {container_name} failed on attempt "
                f"{attempt}/{max_attempts}: {last_error}"
            )

    raise RuntimeError(
        f"Docker container allocation failed after {max_attempts} attempts: "
        f"{last_error}"
    )


def wait_for_container_removal(container_name: str, timeout: int = 30) -> bool:
    """
    Wait for Docker container to be fully removed and resources released.

    Actively polls Docker to verify container is gone, rather than blindly sleeping.
    This is more reliable and often faster than fixed sleep delays.

    Args:
        container_name: Name of Docker container to wait for
        timeout: Maximum seconds to wait (default: 30)

    Returns:
        True if container was removed within timeout, False otherwise

    Example:
        >>> subprocess.run(["docker", "stop", "vespa-test"])
        >>> subprocess.run(["docker", "rm", "vespa-test"])
        >>> if wait_for_container_removal("vespa-test"):
        ...     print("Container fully removed, safe to start new one")
    """
    start = time.time()

    while time.time() - start < timeout:
        # Check if container still exists (running or stopped)
        result = subprocess.run(
            [
                "docker",
                "ps",
                "-a",
                "--filter",
                f"name={container_name}",
                "--format",
                "{{.Names}}",
            ],
            capture_output=True,
            text=True,
            timeout=5,
        )

        if container_name not in result.stdout:
            # Container fully removed from Docker
            # Give Docker a moment to release ports and resources
            wait_for_vespa_indexing(delay=1)
            return True

        # Container still exists, wait and retry
        simulate_processing_delay(delay=0.5, description="docker container removal")

    # Timeout reached
    return False


def cleanup_vespa_container(container_name: str, timeout: int = 30) -> bool:
    """
    Stop, remove, and wait for Vespa container cleanup.

    Combines stop, remove, and wait operations into single reliable cleanup.

    Args:
        container_name: Name of Docker container to cleanup
        timeout: Maximum seconds to wait for cleanup (default: 30)

    Returns:
        True if cleanup succeeded, False otherwise

    Example:
        >>> if cleanup_vespa_container("vespa-test-8081"):
        ...     print("Ready to start new container")
    """
    try:
        # Stop container
        stop_result = subprocess.run(
            ["docker", "stop", container_name], capture_output=True, timeout=timeout
        )

        # Remove container
        remove_result = subprocess.run(
            ["docker", "rm", container_name], capture_output=True, timeout=timeout
        )

        if stop_result.returncode == 0 and remove_result.returncode == 0:
            # Wait for Docker to fully release resources
            return wait_for_container_removal(container_name, timeout=timeout)

        return False

    except Exception as e:
        print(f"⚠️  Error during container cleanup: {e}")
        return False
