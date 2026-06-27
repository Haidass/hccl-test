# HCCL 跨节点 Allreduce 验证工具

## 一、概述

本工具用于在华为昇腾 910B NPU 集群上验证 HCCL（Huawei Collective Communication
Library）跨节点集合通信是否正常。核心测试是 **allreduce**：每张卡创建一个值为
自身 rank 的 tensor，对所有卡做 sum 归约，验证结果是否等于 `0+1+2+...+(N-1)`。

- 单节点 8 卡：期望结果 = 0+1+...+7 = **28**
- 双节点 16 卡：期望结果 = 0+1+...+15 = **120**

如果 allreduce 能在预期时间内完成且数值正确，说明 RoCE 网络、NPU 驱动、CANN
环境、rank_table 配置、TLS 状态全部正常。

工具在本机运行，通过 SSH 并行调度所有目标节点，实时流式打印每台机器的输出。

---

## 二、文件结构

```
/mnt/models/CODE/hccl_test/          （NFS 共享路径，所有节点可见）
├── run_hccl_test.py            主控脚本（在本机运行，SSH 调度所有节点）
├── hccl_test.py                NPU 测试脚本（在 docker 内执行，每步 flush 输出）
├── run_torchrun.sh             启动脚本（在 docker 内设置 CANN/HCCL 环境并调用 torchrun）
├── rank_table.json             排列表（由主控脚本自动生成，无需手写）
└── README.md                   本文档
```

各文件职责：

| 文件 | 运行位置 | 职责 |
|------|----------|------|
| run_hccl_test.py | 本机（控制节点） | 机器选择、SSH 可达性检测、Docker 可用性检测、NPU 占用检测、TLS 状态检测、自动生成 rank_table.json、并行启动 torchrun、实时输出、超时保护、结果判定 |
| run_torchrun.sh | docker 容器内 | source CANN/driver 环境变量、设置 HCCL 参数、调用 torchrun 启动测试 |
| hccl_test.py | docker 容器内（每张卡一个进程） | set_device → init_process_group → all_reduce → barrier → 判定 SUCCESS/FAIL |
| rank_table.json | docker 容器内（通过 NFS 读取） | 描述每个 rank 对应哪台机器的哪张卡、NPU RoCE IP 是什么 |

---

## 三、机器列表

集群共 8 台机器，每台 8 张 910B NPU，共计 64 卡。

| 编号 | 管理IP | 主机名 | 板型 | NPU RoCE IP 范围 | SSH 方式 | TLS 状态 |
|------|--------|--------|------|------------------|----------|----------|
| .5 | 110.129.0.5 | gpu-server-05 | IT21HMDA6_N0 | 192.168.10.50-57 | 密码 (sshpass) | disabled |
| .7 | 110.129.0.7 | gpu-server-06 | IT21HMDA6_N0 | 192.168.10.60-67 | 密码 (sshpass) | disabled |
| .12 | 110.129.0.12 | gpu-server-07 | IT21HMDA6_N0 | 192.168.10.70-77 | 密码 (sshpass) | disabled |
| .14 | 110.129.0.14 | gpu-server-08 | IT21HMDA6_N0 | 192.168.10.80-87 | 密码 (sshpass) | disabled |
| .16 | 110.129.0.16 | gpu-server-02 | IT21HMDC_Bin1 | 192.168.10.116-123 | 免密 (公钥) | no_certs |
| .18 | 110.129.0.18 | gpu-server-03 | IT21HMDC_Bin1 | 192.168.10.124-131 | 免密 (公钥) | no_certs |
| .20 | 110.129.0.20 | gpu-server-00 | IT21HMDC_Bin6 | 192.168.10.100-107 | 免密 (公钥) | disabled |
| .22 | 110.129.0.22 | gpu-server-01 | IT21HMDC_Bin6 | 192.168.10.108-115 | 免密 (公钥) | disabled |

两个板型族：
- **HMDA6**：.5 / .7 / .12 / .14（4 台，密码 SSH）
- **HMDC**：.16 / .18 / .20 / .22（4 台，免密 SSH），其中 .16/.18 是 Bin1，.20/.22 是 Bin6

所有机器均在同一 RoCE 子网 192.168.10.0/24，管理网卡均为 enp189s0f0。

---

## 四、快速开始

```bash
# 交互模式 — 列出全部 8 台机器，输入编号选择
python3 /mnt/models/CODE/hccl_test/run_hccl_test.py

# 双节点跨机测试 — 直接指定机器编号
python3 /mnt/models/CODE/hccl_test/run_hccl_test.py 7 22

# 单节点 8 卡测试
python3 /mnt/models/CODE/hccl_test/run_hccl_test.py 22

# 检查所有 8 台机器的 NPU 占用情况
python3 /mnt/models/CODE/hccl_test/run_hccl_test.py --npu-check

# 检查所有 8 台机器的 TLS 状态
python3 /mnt/models/CODE/hccl_test/run_hccl_test.py --tls-all

# 清理 .16 上的僵尸进程 + 重置 NPU
python3 /mnt/models/CODE/hccl_test/run_hccl_test.py --clean 16

# 同时清理多台
python3 /mnt/models/CODE/hccl_test/run_hccl_test.py --clean 7 22

# 设置静默超时（默认 120s，无输出超过此值则 kill）
python3 /mnt/models/CODE/hccl_test/run_hccl_test.py 7 22 --timeout 60
```

机器编号说明：用 IP 最后一段数字即可（如 `7` = 110.129.0.7，`22` = 110.129.0.22）。
也支持交互模式的连续选择：`2-4` 选第 2~4 台，`2 4` 选第 2 和第 4 台。

---

## 五、完整检查流程

一次完整的 HCCL 验证应按以下步骤进行。工具已将大部分步骤自动化，但了解每步
的含义有助于排查问题。

### 步骤 1：检查 NPU 占用

```bash
python3 /mnt/models/CODE/hccl_test/run_hccl_test.py --npu-check
```

这会 SSH 到每台机器执行 `npu-smi info`，报告每张卡是否空闲。如果某台机器有卡
被占用（残留了之前的训练进程），需要先清理（见第八节）再测试。

判断逻辑：`npu-smi info` 输出中如果出现 "No running processes found in NPU i"
则该卡空闲；如果有进程行则该卡被占用。

### 步骤 2：检查 TLS 状态

```bash
python3 /mnt/models/CODE/hccl_test/run_hccl_test.py --tls-all
```

这是**最关键的检查项**。TLS 不一致是 HCCL 跨节点失败的第一大根因。

工具会 SSH 到每台机器，对 8 张卡逐一执行 `hccn_tool -i N -tls -g`，报告每张卡
的 TLS 状态：
- **disabled** — TLS 开关关闭（正常）
- **no_certs** — 没有证书，TLS 不可用（正常，等效于关闭）
- **enabled** — TLS 开关开启（异常！会导致与其他机器通信失败）

所有机器必须处于 disabled 或 no_certs 状态。只要有一台机器的某张卡是 enabled，
跨节点 HCCL 就会失败。

### 步骤 3：运行单节点测试

先对每台机器单独做 8 卡 allreduce，确认单机环境正常：

```bash
python3 /mnt/models/CODE/hccl_test/run_hccl_test.py 5     # .5 单节点
python3 /mnt/models/CODE/hccl_test.py 22    # .22 单节点
```

期望输出：`===== SUCCESS ===== allreduce=28.0 expected=28`

单节点通过说明该机器的 Docker 环境、CANN、torch_npu、NPU 驱动、单机 HCCL 全部
正常。如果单节点就失败，问题在该机器自身环境（见第七节）。

### 步骤 4：运行跨节点测试

选两台机器做 16 卡 allreduce：

```bash
python3 /mnt/models/CODE/hccl_test/run_hccl_test.py 7 22
```

工具会自动：
1. 检测 SSH 可达性、Docker 可用性、NPU 占用
2. 检查 TLS 状态
3. 生成 rank_table.json（version "1.0"）
4. 在两台机器上并行启动 torchrun
5. 实时流式打印输出（带颜色前缀区分机器）
6. 检测 "all_reduce DONE" 和 "===== SUCCESS =====" 判定结果
7. 超时保护：无输出超过 120s（可调）自动 kill

期望输出：`===== SUCCESS ===== allreduce=120.0 expected=120`

跨节点通过说明 RoCE 网络、rank_table、TLS、环境变量全部正确。

### 步骤 5：（可选）跨板型族测试

选不同板型族的两台机器，验证跨族通信：

```bash
python3 /mnt/models/CODE/hccl_test/run_hccl_test.py 7 22    # HMDA6 + HMDC
python3 /mnt/models/CODE/hccl_test/run_hccl_test.py 5 16    # HMDA6 + HMDC
```

已验证：HMDA6 + HMDC 跨板型族在 TLS 全部 disabled 后通信正常。

---

## 六、工作原理

### 6.1 allreduce 测试原理

每张 NPU 卡上创建一个值为自身全局 rank 的 tensor：

```
rank 0 → tensor(0.0)
rank 1 → tensor(1.0)
...
rank 15 → tensor(15.0)
```

对所有卡做 `dist.all_reduce(tensor, op=SUM)`，每张卡上的 tensor 都会变成所有卡
值的总和。16 卡时期望结果 = 0+1+2+...+15 = 120。

rank 0 检查 `abs(result - 120) < 0.01`，输出 SUCCESS 或 FAIL。

这个测试覆盖了完整的通信链路：RoCE 网络初始化 → 通信域建立 → 数据传输 →
同步屏障。

### 6.2 rank_table.json 格式

rank_table 是 HCCL 的核心配置文件，告诉每张卡"我是谁、我的 IP 是什么、其他卡
在哪里"。工具会根据选择的机器自动生成。

正确格式（CANN 8.3.RC1 要求 version "1.0"）：

```json
{
    "status": "completed",
    "version": "1.0",
    "server_count": "2",
    "server_list": [
        {
            "server_id": "110.129.0.7",
            "device": [
                {"device_id": "0", "device_ip": "192.168.10.60", "rank_id": "0"},
                {"device_id": "1", "device_ip": "192.168.10.61", "rank_id": "1"},
                ...
                {"device_id": "7", "device_ip": "192.168.10.67", "rank_id": "7"}
            ]
        },
        {
            "server_id": "110.129.0.22",
            "device": [
                {"device_id": "0", "device_ip": "192.168.10.108", "rank_id": "8"},
                ...
                {"device_id": "7", "device_ip": "192.168.10.115", "rank_id": "15"}
            ]
        }
    ]
}
```

字段含义：
- **server_id** — 节点的管理 IP（如 110.129.0.7），torchrun 的 --master_addr 必须等于第一个 server_id
- **device_id** — 节点内的本地卡号（0-7，每台机器从 0 开始）
- **device_ip** — NPU 的 RoCE IP（如 192.168.10.60），必须与 `hccn_tool -i N -ip -g` 输出一致
- **rank_id** — 全局 rank 号（0-7 给第一台，8-15 给第二台，依此类推）
- **version** — 必须是 "1.0"，用 "2.0" 会报 "Ranktable version is not supported"

### 6.3 环境变量

run_torchrun.sh 在 docker 容器内设置以下环境变量：

| 变量 | 值 | 作用 |
|------|----|------|
| LD_LIBRARY_PATH | 追加 hccl/lib64 | CANN 的 set_env.sh 不含此路径，不加会导致 `import torch_npu` 报 libhccl.so 找不到 |
| HCCL_CONNECT_TIMEOUT | 300 | HCCL 建连超时（秒），必须 >= 120 且 <= 7200 |
| HCCL_EXEC_TIMEOUT | 300 | HCCL 执行超时（秒），必须 >= 120 |
| RANK_TABLE_FILE | /mnt/models/CODE/hccl_test/rank_table.json | rank_table 路径 |
| HCCL_SOCKET_IFNAME | enp189s0f0 | 管理网卡名，不设会导致 allreduce 无限 hang |
| PYTHONUNBUFFERED | 1 | Python 输出不缓冲，确保实时看到日志 |

### 6.4 torchrun 启动参数

```bash
torchrun --nproc_per_node=8 --nnodes=2 --node_rank=0 \
    --master_addr=110.129.0.7 --master_port=29501 \
    /mnt/models/CODE/hccl_test/hccl_test.py
```

- --nproc_per_node=8 — 每台机器 8 个进程（对应 8 张卡）
- --nnodes=2 — 共 2 台机器
- --node_rank=0/1 — 当前机器是第几台（第一台=0，第二台=1）
- --master_addr — 第一台机器的管理 IP（必须等于 rank_table 中第一个 server_id）
- --master_port=29501 — torchrun 的 TCPStore 端口

torchrun 会为每张卡设置 RANK、WORLD_SIZE、LOCAL_RANK 环境变量，hccl_test.py
读取这些变量确定自己的身份。

### 6.5 Docker 容器要求

所有机器上运行名为 `verl` 的 docker 容器，需满足：
- 网络模式：host（RoCE 通信必须用主机网络）
- 设备挂载：/dev/davinci0-7、/dev/davinci_manager、/dev/devmm_svm、/dev/hisi_hdc
- 驱动挂载：/usr/local/Ascend/driver
- NFS 挂载：/mnt（用于共享 rank_table.json 和测试脚本）
- 权限：privileged

---

## 七、故障排查指南

### 按现象快速定位

| 现象 | 最可能的原因 | 跳转到 |
|------|-------------|--------|
| 跨节点 allreduce 无限 hang（无任何输出） | HCCL_SOCKET_IFNAME 未设置 | 7.2 |
| 跨节点 allreduce 快速失败，报 hcclCommInitRootInfoConfig error code 1 | TLS 不一致 | 7.1 |
| 单节点也失败，import torch_npu 报 libhccl.so 找不到 | LD_LIBRARY_PATH 缺 hccl/lib64 | 7.3 |
| 报 "Ranktable version is not supported" | rank_table version 用了 "2.0" | 7.4 |
| 报 "json object has no property called group_count" | rank_table 缺 version 字段 | 7.4 |
| 报 HCCL_CONNECT_TIMEOUT "greater than or equal to 120s" | 超时参数 < 120 | 7.5 |
| SSH 连接被拒 / Permission denied | SSH 互信未配置或密码错误 | 7.6 |
| SSH 报 REMOTE HOST IDENTIFICATION HAS CHANGED | known_hosts 中有旧主机密钥 | 7.7 |
| 报 NPU 设备找不到 / docker exec 失败 | Docker 容器未启动或设备未挂载 | 7.8 |

### 7.1 TLS 不一致（第一大根因）

**症状**：单节点测试两台机器都通过，但跨节点 allreduce 快速失败，报
`hcclCommInitRootInfoConfig error code 1`。

**原理**：HCCL 在建立 RoCE 连接时会协商 TLS。如果一台机器的 NPU 开了 TLS
（tls=1），另一台没开（tls=0 或无证书），协商失败，连接立即被拒绝。

**排查**：
```bash
python3 /mnt/models/CODE/hccl_test/run_hccl_test.py --tls-all
```
如果输出中有任何 `enabled`，就是问题所在。

也可以手动检查单台机器：
```bash
# 在目标机器上执行
hccn_tool -i 0 -tls -g
# 输出 "tls switch[0]" = disabled（正常）
# 输出 "tls switch[1]" = enabled（异常！）
# 输出 "No certificate found" = 无证书（正常，等效 disabled）
```

检查所有 8 张卡：
```bash
for i in $(seq 0 7); do hccn_tool -i $i -tls -g 2>&1; done
```

**修复**：在 TLS enabled 的机器上，对所有 8 张卡关闭 TLS：
```bash
for i in $(seq 0 7); do
    hccn_tool -i $i -tls -s enable 0
done
```

修复后重新检查确认全部 disabled：
```bash
python3 /mnt/models/CODE/hccl_test/run_hccl_test.py --tls-all
```

**重要**：曾经误以为不同板型族（HMDA6 + HMDC）之间不兼容会导致跨节点失败。
这是错误结论。实际验证：.7(HMDA6) + .22(HMDC) 在 TLS 修复后跨节点 allreduce=120
成功。真正的根因始终是 TLS 不一致，与板型无关。

### 7.2 allreduce 无限 hang

**症状**：跨节点测试启动后，输出到 "init_process_group DONE" 之后就卡住，
没有任何新输出，也不报错。

**原理**：HCCL 需要通过管理网卡建立 TCPStore 连接。如果不设置
HCCL_SOCKET_IFNAME，HCCL 会尝试自动检测网卡，但经常检测失败且不报错，
导致 allreduce 无限等待。

**排查**：检查 run_torchrun.sh 中是否设置了 HCCL_SOCKET_IFNAME：
```bash
docker exec verl bash -c 'echo $HCCL_SOCKET_IFNAME'
# 应输出 enp189s0f0
```

**修复**：run_torchrun.sh 中已设置 `export HCCL_SOCKET_IFNAME=enp189s0f0`。
如果手动启动 torchrun，务必加上此变量。

**诊断技巧**：设置 HCCL_SOCKET_IFNAME 后，hang 会变成 fast-fail（立即报
hcclCommInitRootInfoConfig error code 1），更容易定位问题。所以即使会导致
快速失败，也一定要设置此变量。

### 7.3 libhccl.so 找不到

**症状**：在 docker 内 `import torch_npu` 时报：
```
ImportError: libhccl.so: cannot open shared object file: No such file or directory
```

**原理**：CANN 的 set_env.sh 会设置大部分环境变量，但**不会**把 HCCL 库路径
加入 LD_LIBRARY_PATH。需要手动添加。

**修复**：在 source set_env.sh 之后追加：
```bash
export LD_LIBRARY_PATH=/usr/local/Ascend/cann/ascend-toolkit/latest/hccl/lib64:$LD_LIBRARY_PATH
```

run_torchrun.sh 中已包含此行。如果在其他容器/脚本中运行，需手动添加。

### 7.4 rank_table 版本问题

**症状**：HCCL 初始化时报以下错误之一：
```
Ranktable version is not supported
json object has no property called group_count
Please check if the ranktable file is configured with a 'version' field
```

**原理**：CANN 8.3.RC1 对 rank_table 格式有严格要求：
- version "2.0" → 不支持，报 "Ranktable version is not supported"
- 没有 version 字段 → 报 "no property called group_count"
- version "1.0" → 正常解析

**修复**：确保 rank_table.json 中有 `"version": "1.0"`。工具自动生成的
rank_table 已使用正确版本，无需手动修改。

如果手动编写 rank_table，务必用 "1.0"。

### 7.5 HCCL 超时参数错误

**症状**：HCCL 初始化时报：
```
HCCL_CONNECT_TIMEOUT is invalid, it should be a number greater than or equal
to 120s and less than or equal to 7200s (EI0001)
```

**原理**：CANN 8.3.RC1 要求 HCCL_CONNECT_TIMEOUT 和 HCCL_EXEC_TIMEOUT 必须
在 120-7200 秒之间。设为 60 等小于 120 的值会被拒绝。

**修复**：
```bash
export HCCL_CONNECT_TIMEOUT=300    # 必须 >= 120, <= 7200
export HCCL_EXEC_TIMEOUT=300       # 必须 >= 120
```

run_torchrun.sh 中已设为 300。

### 7.6 SSH 互信/密码问题

**症状**：工具报 "SSH FAILED — skip"，或手动 SSH 时 Permission denied。

**排查**：
```bash
# 密码机器（.5/.7/.12/.14）— 使用 sshpass
sshpass -p '密码' ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null root@110.129.0.12 hostname

# 免密机器（.16/.18/.20/.22）— 使用公钥
ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null root@110.129.0.22 hostname
```

**修复**：
- 密码错误：更新 run_hccl_test.py 中 MACHINES 列表对应机器的 "password" 字段
- 公钥未配置：在本机生成密钥并分发到目标机器
  ```bash
  ssh-keygen -t ed25519 -N "" -f ~/.ssh/id_ed25519
  ssh-copy-id root@110.129.0.22
  ```

torchrun 跨节点启动时，master 节点需要 SSH 到 worker 节点进行 bootstrap，
因此双向互信是必需的。

### 7.7 known_hosts 主机密钥冲突

**症状**：SSH 时报：
```
WARNING: REMOTE HOST IDENTIFICATION HAS CHANGED!
Permission denied (publickey,password).
```

**原理**：目标机器重装系统或更换 SSH 密钥后，本机 known_hosts 中记录的旧密钥
与新的不匹配。注意：`StrictHostKeyChecking=no` 只能自动接受新密钥，**不能**
覆盖已改变的密钥冲突。

**修复**：
```bash
# 清除单台机器的旧记录
ssh-keygen -f "/root/.ssh/known_hosts" -R "110.129.0.12"

# 清除后再连（会自动接受新密钥）
ssh root@110.129.0.12
```

工具的 SSH_OPTS 已包含 `-o UserKnownHostsFile=/dev/null`，可完全绕过
known_hosts 检查，从根本上避免此问题。

### 7.8 Docker 容器问题

**症状**：工具报 "Docker=FAIL"，或 docker exec 超时。

**排查**：
```bash
# 检查容器是否存在且运行中
docker ps | grep verl

# 检查 NPU 设备是否挂载
docker exec verl ls /dev/davinci0 /dev/davinci_manager

# 检查 CANN 是否可用
docker exec verl ls /usr/local/Ascend/cann/ascend-toolkit/set_env.sh
```

**修复**：
- 容器未启动：`docker start verl` 或重新创建（参考 Docker 启动模板见第九节）
- 设备未挂载：需要重新创建容器时加上 `--device /dev/davinci0 ...` 参数
- CANN 未安装：在容器内安装 CANN toolkit

---

## 八、进程清理

当测试或训练异常退出时，NPU 上可能残留进程，导致卡被占用。清理方法：

### 8.1 用工具自动清理

```bash
# 清理单台机器
python3 /mnt/models/CODE/hccl_test/run_hccl_test.py --clean 16

# 同时清理多台
python3 /mnt/models/CODE/hccl_test/run_hccl_test.py --clean 7 22
```

工具会依次执行：
1. 在 docker 容器内 `pkill -9 -f 'python.*torch'`、`pkill -9 -f torchrun`、
   `pkill -9 -f pretrain_gpt`
2. 在宿主机 `pkill -9 -f torchrun`
3. 等待 2 秒后检查 NPU 占用
4. 仍有占用的卡执行 `npu-smi set -t reset -i <NPU_ID> -c 0` 重置
5. 等待 10 秒后再次检查，报告结果

### 8.2 手动清理

如果工具清理无效，可在目标机器上手动操作：

```bash
# 1. 查看占用进程
npu-smi info

# 2. 在 docker 内杀进程
docker exec verl pkill -9 -f 'python.*torch'
docker exec verl pkill -9 -f torchrun

# 3. 在宿主机杀进程
pkill -9 -f torchrun

# 4. 如果卡仍被占用，逐卡重置
yes y | npu-smi set -t reset -i 0 -c 0
yes y | npu-smi set -t reset -i 1 -c 0
# ... 对每张被占用的卡执行

# 5. 如果重置也无效，最后手段：重启机器
reboot
```

### 8.3 检查清理结果

```bash
# 清理后确认所有卡空闲
python3 /mnt/models/CODE/hccl_test/run_hccl_test.py --npu-check
```

输出 "All 8 NPUs free" 即表示清理成功。

---

## 九、Docker 容器启动模板

如果 verl 容器丢失或需要重建，参考以下启动命令（需根据实际路径调整）：

```bash
docker run -d \
  --name verl \
  --privileged \
  --network host \
  --device /dev/davinci0 --device /dev/davinci1 \
  --device /dev/davinci2 --device /dev/davinci3 \
  --device /dev/davinci4 --device /dev/davinci5 \
  --device /dev/davinci6 --device /dev/davinci7 \
  --device /dev/davinci_manager \
  --device /dev/devmm_svm \
  --device /dev/hisi_hdc \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
  -v /usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64 \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  -v /etc/ascend_install.info:/etc/ascend_install.info \
  -v /mnt:/mnt \
  -v /home:/home \
  <image> \
  sleep infinity
```

注意：
- 用 `sleep infinity` 作为启动命令，不要用 `/bin/bash`（会立即退出）
- `--network host` 是必须的，RoCE 通信需要主机网络栈
- 如果旧容器删不掉（docker rm -f 卡住），换个容器名即可，不要死等

---

## 十、常见错误速查表

| 错误信息 | 根因 | 修复方法 |
|----------|------|----------|
| hcclCommInitRootInfoConfig error code 1 | TLS 不一致 | `hccn_tool -i 0-7 -tls -s enable 0` 关闭 TLS |
| allreduce 无限 hang 无输出 | HCCL_SOCKET_IFNAME 未设 | `export HCCL_SOCKET_IFNAME=enp189s0f0` |
| libhccl.so not found | LD_LIBRARY_PATH 缺 hccl/lib64 | 追加 hccl/lib64 到 LD_LIBRARY_PATH |
| Ranktable version is not supported | rank_table version="2.0" | 改为 version="1.0" |
| no property called group_count | rank_table 缺 version 字段 | 添加 "version": "1.0" |
| HCCL_CONNECT_TIMEOUT invalid | 超时 < 120 | 设为 120-7200 之间 |
| REMOTE HOST IDENTIFICATION HAS CHANGED | known_hosts 旧密钥 | `ssh-keygen -R <IP>` 清除后重连 |
| Permission denied (publickey,password) | SSH 密码错或公钥未配 | 更新密码或配置公钥互信 |
| No running processes found | 正常信息，表示卡空闲 | 无需处理 |
| Get invalid major cmd | hccn_tool 用了 -l 参数 | 用 -g（get）而不是 -l（list） |

---

## 十一、功能特性

- 实时输出：每台机器的输出带颜色前缀并行流式打印，一眼区分来源
- 自动检测：SSH 可达性、Docker 可用性、NPU 占用、TLS 状态全量扫描
- 自动生成 rank_table.json：version "1.0"，CANN 8.3.RC1 兼容，无需手写
- 超时保护：基于静默检测（无输出超时则 kill），测试完成后 10s grace period
  自动清理残留进程
- 结果判定：自动检测 "all_reduce DONE" 和 "===== SUCCESS ====="
- 板型信息提示：选择不同板型族时仅提示信息（已验证跨族可用），不再误报为阻断

---

## 十二、验证记录

| 日期 | 测试 | 机器 | 结果 |
|------|------|------|------|
| 2025-06-25 | 单节点 8 卡 | .22 | PASS, allreduce=28 |
| 2025-06-25 | 跨节点 16 卡 | .7 + .22 | PASS, allreduce=120, ~46s |
| 2025-06-25 | 跨节点 16 卡 | .16 + .22 | PASS (同板型族, 预期通过) |
| 2025-06-27 | TLS 全量检查 | 全部 8 台 | 全部 disabled/no_certs, 状态正常 |
| 2025-06-27 | NPU 占用检查 | 全部 8 台 | 全部 8x8=64 卡空闲 |

关键发现：
- .7(IT21HMDA6) + .22(IT21HMDC) 跨板型族通信成功，证明"板型不兼容"结论是错误的
- 真正的根因始终是 TLS 不一致，与板型无关
- .12 和 .14 此前因 known_hosts 旧密钥冲突 + 密码变更导致 SSH 不可达，已修复
