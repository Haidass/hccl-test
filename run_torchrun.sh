#!/bin/bash
# HCCL test launcher — runs inside docker verl container on each node.
# Usage: bash run_torchrun.sh NODE_RANK NNODES MASTER_ADDR [NPROC] [PORT] [IFACE]
set -e

NODE_RANK=$1
NNODES=$2
MASTER_ADDR=$3
NPROC=${4:-8}
PORT=${5:-29501}
IFACE=${6:-enp189s0f0}
RANK_TABLE=${RANK_TABLE_FILE:-/mnt/models/CODE/hccl_test/rank_table.json}

echo "=== run_torchrun.sh: node_rank=$NODE_RANK nnodes=$NNODES master=$MASTER_ADDR nproc=$NPROC ==="

source /root/miniconda3/etc/profile.d/conda.sh
conda activate ms 2>/dev/null || conda activate verl_pt27_25rc3 2>/dev/null || true
source /usr/local/Ascend/cann/ascend-toolkit/set_env.sh 2>/dev/null || true
source /usr/local/Ascend/driver/bin/setenv.bash 2>/dev/null || true
export LD_LIBRARY_PATH=/usr/local/Ascend/cann/ascend-toolkit/latest/hccl/lib64:$LD_LIBRARY_PATH
export HCCL_CONNECT_TIMEOUT=300
export HCCL_EXEC_TIMEOUT=300
export RANK_TABLE_FILE=$RANK_TABLE
export HCCL_SOCKET_IFNAME=$IFACE
export PYTHONUNBUFFERED=1

echo "=== env ready, launching torchrun ==="
exec torchrun --nproc_per_node=$NPROC --nnodes=$NNODES --node_rank=$NODE_RANK \
    --master_addr=$MASTER_ADDR --master_port=$PORT \
    /mnt/models/CODE/hccl_test/hccl_test.py
