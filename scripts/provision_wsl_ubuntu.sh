#!/usr/bin/env bash
set -euo pipefail

if [[ ${EUID} -ne 0 ]]; then
  echo "Run as root: wsl.exe -d Ubuntu-24.04 -u root -- bash scripts/provision_wsl_ubuntu.sh" >&2
  exit 1
fi

export DEBIAN_FRONTEND=noninteractive

apt-get update
apt-get install -y --no-install-recommends \
  ca-certificates \
  curl \
  git \
  gnupg \
  jq \
  python3-dev \
  python3-pip \
  python3-venv \
  rsync \
  unzip

# Docker's signed apt repository, following the official Ubuntu instructions.
install -m 0755 -d /etc/apt/keyrings
curl -4 -fsSL --retry 8 --retry-all-errors --retry-delay 3 \
  https://download.docker.com/linux/ubuntu/gpg \
  -o /etc/apt/keyrings/docker.asc
chmod a+r /etc/apt/keyrings/docker.asc

arch=$(dpkg --print-architecture)
codename=$(. /etc/os-release && printf '%s' "${UBUNTU_CODENAME:-${VERSION_CODENAME}}")
printf '%s\n' \
  'Types: deb' \
  'URIs: https://download.docker.com/linux/ubuntu' \
  "Suites: ${codename}" \
  'Components: stable' \
  "Architectures: ${arch}" \
  'Signed-By: /etc/apt/keyrings/docker.asc' \
  > /etc/apt/sources.list.d/docker.sources

apt-get update
apt-get install -y \
  containerd.io \
  docker-buildx-plugin \
  docker-ce \
  docker-ce-cli \
  docker-compose-plugin

systemctl enable --now docker
docker version
# Docker Hub is DNS-intercepted on the experiment network. Pull the official
# Docker Library mirror on AWS Public ECR, whose TLS chain validates locally,
# and keep the exact content digest in the provisioning log.
docker pull public.ecr.aws/docker/library/hello-world:latest
docker image inspect public.ecr.aws/docker/library/hello-world:latest \
  --format '{{json .RepoDigests}}'
docker run --rm public.ecr.aws/docker/library/hello-world:latest

printf '%s\n' \
  "Ubuntu provisioning complete." \
  "Run scripts/bootstrap_wsl.sh from the TraceCalib repository root next."
