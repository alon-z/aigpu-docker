# GPU bootstrap image

`ghcr.io/alon-z/aigpu-docker:latest` is an Ubuntu 24.04 bootstrap image for
Linux amd64 GPU hosts. It includes Python, uv, Git, download tools, SSH,
Tailscale and a C compiler for runtime extensions. The host must supply
the NVIDIA driver and container runtime.

**Breaking change** — install your workload after startup. The image has no
PyTorch, CUDA toolkit, ComfyUI server or preinstalled nodes. The directories
under `/root/ComfyUI` are empty data locations. Startup scripts can check for
`/etc/aigpu-bootstrap`. The default command keeps the container alive.
Supply SSH credentials and start any required services at runtime. Generate
fresh SSH host keys with `ssh-keygen -A` before starting sshd.

Build locally with `docker build -f Dockerfile.bootstrap -t gpu-bootstrap .`.
Check GPU visibility with `docker run --rm --gpus all gpu-bootstrap nvidia-smi`.

The bootstrap workflow tests the image and checks a 500 MB compressed
archive limit before publishing. Use a per-commit `pod-<short-sha>` tag to pin
a build. The previous full ComfyUI image is available as
`ghcr.io/alon-z/aigpu-docker:pod-4436838` at
`sha256:d42868a54108361b26b4a439a9d60c33d7e8e6404e107eb81484c7b5ccd456d0`.

The original `Dockerfile` still builds the full CUDA-specific pod and
serverless variants. See [Toolkit](toolkit/README.md) for the Toolkit image.
