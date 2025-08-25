# 机器人云端推理 gRPC 部署指南

这个指南将帮你设置一个基于 gRPC 的机器人云端推理系统，允许机器人通过网络连接到云端服务器进行推理计算。

## 系统架构

```
机器人端 (本地)           网络           云端服务器
┌─────────────────┐                    ┌─────────────────┐
│  ROS 传感器数据  │                    │   推理模型      │
│  摄像头图像     │    ─ gRPC ─>       │   GPU 计算      │
│  关节状态       │                    │   动作生成      │
│  执行动作指令   │    <─ gRPC ─       │                 │
└─────────────────┘                    └─────────────────┘
```

## 文件说明

- `robot_control.proto` - gRPC 协议定义文件
- `robot_control_server.py` - 云端推理服务器
- `scripts/agilex_inference_grpc_client.py` - 机器人端 gRPC 客户端
- `test_grpc_connection.py` - 连接测试工具
- `setup_grpc.sh` - 环境设置脚本

## 快速开始

### 1. 环境准备

```bash
# 运行环境设置脚本
./setup_grpc.sh

# 或手动安装依赖
pip install grpcio grpcio-tools

# 生成 gRPC Python 代码
python -m grpc_tools.protoc -I. --python_out=. --grpc_python_out=. robot_control.proto
```

### 2. 启动云端推理服务器

在有 GPU 的云端服务器上运行：

```bash
python robot_control_server.py \
  --pretrained_model_name_or_path /path/to/your/rdt/model \
  --lang_embeddings_path /path/to/your/language/embeddings.pt \
  --config_path configs/base.yaml \
  --port 50051
```

**参数说明：**
- `--pretrained_model_name_or_path`: RDT 模型路径
- `--lang_embeddings_path`: 语言指令嵌入文件路径
- `--port`: gRPC 服务端口（默认 50051）

### 3. 测试连接

在部署机器人客户端之前，先测试连接：

```bash
python test_grpc_connection.py --server_address YOUR_CLOUD_SERVER_IP:50051
```

例如：
```bash
python test_grpc_connection.py --server_address 192.168.1.100:50051
```

### 4. 启动机器人客户端

在机器人端运行：

```bash
python scripts/agilex_inference_grpc_client.py \
  --cloud_server_address YOUR_CLOUD_SERVER_IP:50051 \
  --max_publish_step 10000 \
  --publish_rate 30 \
  --chunk_size 64
```

**主要参数：**
- `--cloud_server_address`: 云端服务器地址和端口
- `--max_publish_step`: 最大执行步数
- `--publish_rate`: 动作发布频率（Hz）
- `--chunk_size`: 动作序列长度

## 网络配置

### 防火墙设置

云端服务器需要开放 gRPC 端口：

```bash
# Ubuntu/Debian
sudo ufw allow 50051

# CentOS/RHEL
sudo firewall-cmd --permanent --add-port=50051/tcp
sudo firewall-cmd --reload
```

### 网络延迟优化

为了减少网络延迟，建议：

1. **使用高速网络连接**（千兆以太网或 WiFi 6）
2. **优化图像传输**：
   - 降低图像分辨率（如 320x240）
   - 增加 JPEG 压缩率
   - 只传输必要的摄像头图像

3. **批量动作处理**：
   - 使用较大的 `chunk_size`（如 64）
   - 减少推理频率

## 故障排除

### 常见问题

1. **连接超时**
   ```
   grpc._channel._InactiveRpcError: <_InactiveRpcError of RPC that terminated with: status = StatusCode.UNAVAILABLE, details = "failed to connect to all addresses"
   ```
   - 检查服务器 IP 地址和端口
   - 确认防火墙设置
   - 验证网络连通性：`ping YOUR_CLOUD_SERVER_IP`

2. **推理错误**
   ```
   Error in GetAction: ...
   ```
   - 检查模型文件路径
   - 确认语言嵌入文件存在
   - 查看服务器端日志

3. **图像传输问题**
   - 检查图像编码/解码
   - 验证摄像头数据格式
   - 调整图像大小和质量

### 调试模式

启动客户端时添加调试选项：

```bash
python scripts/agilex_inference_grpc_client.py \
  --cloud_server_address YOUR_CLOUD_SERVER_IP:50051 \
  --disable_puppet_arm  # 禁用机械臂执行，仅测试推理
```

### 性能监控

在服务器端添加性能监控：

```python
# 在 robot_control_server.py 中添加
import psutil
import GPUtil

def log_system_stats():
    # CPU 使用率
    cpu_percent = psutil.cpu_percent()
    # 内存使用率
    memory_percent = psutil.virtual_memory().percent
    # GPU 使用率
    gpus = GPUtil.getGPUs()
    gpu_load = gpus[0].load * 100 if gpus else 0
    
    print(f"System: CPU {cpu_percent}%, Memory {memory_percent}%, GPU {gpu_load}%")
```

## 高级配置

### 安全连接 (TLS)

如果需要加密连接，修改服务器启动：

```python
# 在 robot_control_server.py 中
import ssl

def serve_secure(args):
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=10))
    # 添加 SSL 凭证
    with open('server.key', 'rb') as f:
        private_key = f.read()
    with open('server.crt', 'rb') as f:
        certificate_chain = f.read()
    
    credentials = grpc.ssl_server_credentials([(private_key, certificate_chain)])
    server.add_secure_port(f'[::]:{args.port}', credentials)
```

### 负载均衡

对于多台云端服务器，可以使用 gRPC 的负载均衡：

```python
# 客户端连接多个服务器
servers = ["server1:50051", "server2:50051", "server3:50051"]
channel = grpc.insecure_channel(f"ipv4:///{','.join(servers)}")
```

## 部署检查清单

- [ ] 云端服务器环境配置完成
- [ ] 模型文件和语言嵌入文件就位
- [ ] 防火墙端口开放
- [ ] gRPC 连接测试通过
- [ ] 机器人端 ROS 环境正常
- [ ] 网络延迟在可接受范围内（<100ms）
- [ ] 推理性能满足实时要求

## 支持

如果遇到问题，请检查：
1. 网络连接状态
2. 服务器和客户端日志
3. 模型文件完整性
4. ROS 话题数据正常

祝你部署成功！🚀
