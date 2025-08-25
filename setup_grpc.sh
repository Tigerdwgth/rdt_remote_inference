#!/bin/bash

# 机器人云端推理启动脚本

echo "RoboticsTransformer gRPC Cloud Inference Setup"
echo "============================================="

# 检查 gRPC 依赖
echo "Checking gRPC dependencies..."
python -c "import grpc; import grpc_tools" 2>/dev/null
if [ $? -ne 0 ]; then
    echo "Installing gRPC dependencies..."
    pip install grpcio grpcio-tools
fi

# 生成 gRPC Python 代码（如果不存在）
if [ ! -f "robot_control_pb2.py" ] || [ ! -f "robot_control_pb2_grpc.py" ]; then
    echo "Generating gRPC Python code..."
    python -m grpc_tools.protoc -I. --python_out=. --grpc_python_out=. robot_control.proto
fi

echo ""
echo "Setup completed! Now you can run:"
echo ""
echo "1. Start cloud inference server:"
echo "   python robot_control_server.py \\"
echo "     --pretrained_model_name_or_path /path/to/your/model \\"
echo "     --lang_embeddings_path /path/to/your/embeddings.pt \\"
echo "     --port 50051"
echo ""
echo "2. Start robot client:"
echo "   python scripts/agilex_inference_grpc_client.py \\"
echo "     --cloud_server_address YOUR_CLOUD_SERVER_IP:50051"
echo ""
echo "Example cloud server address: 192.168.1.100:50051"
echo ""
