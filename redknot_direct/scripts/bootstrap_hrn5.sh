#!/usr/bin/env bash
# Safe Ascend 950DT hrn5 RDMA provider bootstrap.
# Links ONLY GLIBC_2.34 libhrn5* from /host-lib64; NEVER exposes host GLIBC_2.38 libc/libibverbs.
set -euo pipefail

mkdir -p /tmp/rdma-providers /etc/libibverbs.d
if ls /host-lib64/libhrn5* >/dev/null 2>&1; then
    ln -sf /host-lib64/libhrn5* /tmp/rdma-providers/
    echo "/tmp/rdma-providers" > /etc/ld.so.conf.d/rdma-providers.conf
    ldconfig
    printf "driver /tmp/rdma-providers/libhrn5\n" > /etc/libibverbs.d/hrn5.driver
    echo "[bootstrap_hrn5] registered hrn5 provider from /host-lib64"
else
    echo "[bootstrap_hrn5] WARNING: /host-lib64/libhrn5* not found" >&2
fi
if command -v ibv_devices >/dev/null 2>&1; then
    ibv_devices || true
fi
