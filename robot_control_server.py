#!/usr/bin/env python3
"""
云端推理服务端 - 接收机器人状态，返回推理动作
"""

import argparse
import base64
import io
import time
import yaml
from concurrent import futures

import cv2
import grpc
import numpy as np
import torch
from PIL import Image as PImage

import robot_control_pb2
import robot_control_pb2_grpc
# from scripts.agilex_model import create_model
class FakePolicy(torch.nn.Module):
    def step(self, proprio, images, text_embeds):
        #save image to ./obsimg
        for i, img in enumerate(images):
            img.save(f"./obsimg/{i}.png")
            break
        return self.forward(proprio)
    def __init__(self):
        super().__init__()
        self.horizon=15
        self.left1 = [-0.00133514404296875, 0.00209808349609375, 0.01583099365234375, -0.032616615295410156, -0.00286102294921875, 0.00095367431640625, -0.3393220901489258]
        self.right1 = [-0.00133514404296875, 0.00247955322265625, 0.01583099365234375, -0.032616615295410156, -0.00286102294921875, 0.00095367431640625, -0.3397035598754883]
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    def forward(self,proprio):
        self.left1 = torch.tensor(self.left1).to(self.device)
        self.right1 = torch.tensor(self.right1).to(self.device)
        
        # return  torch.zeros((self.horizon,proprio.shape[0], 14), dtype=torch.float32).cuda()  # 返回全零动作作为占位符
        
        init_action= torch.stack([torch.cat([self.left1, self.right1], dim=0) for _ in range(self.horizon)], dim=0).unsqueeze(0)
        # assert init_action.shape==(self.horizon,proprio.shape[0], 14)
        return init_action

class RobotControlServicer(robot_control_pb2_grpc.RobotControlServiceServicer):
    def __init__(self, args):
        self.args = args
        self.policy = None
        self.lang_embeddings = None
        self.config = None
        self.init_model()
        
    def init_model(self):
        """初始化推理模型"""
        self.policy = FakePolicy()
        
    def GetAction(self, request, context):
        """处理获取动作的请求"""
        try:
            start_time = time.time()
            
            # print(request)
            # 解析关节位置
            joint_positions = torch.tensor(list(request.joint_positions), dtype=torch.float32).cuda()
            joint_positions = joint_positions.unsqueeze(0)  # [1, 14]
            
            # 解析图像数据
            images = []
            camera_order = ['cam_high', 'cam_right_wrist', 'cam_left_wrist']
            
            # 创建图像字典用于排序
            image_dict = {}
            for img_data in request.images:
                # 解码JPEG图像
                img_bytes = img_data.image_data
                img_array = cv2.imdecode(np.frombuffer(img_bytes, np.uint8), cv2.IMREAD_COLOR)
                image_dict[img_data.camera_name] = img_array
            
            # 按照训练时的顺序排列图像 (前一帧和当前帧)
            # 这里假设我们只有当前帧，前一帧使用相同图像
            for camera_name in camera_order:
                if camera_name in image_dict:
                    img = image_dict[camera_name]
                    pil_img = PImage.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
                    images.extend([pil_img, pil_img])  # 前一帧和当前帧
                else:
                    # 如果缺少摄像头数据，使用空图像
                    dummy_img = PImage.new('RGB', (640, 480), color=(0, 0, 0))
                    images.extend([dummy_img, dummy_img])
            
            # 推理获取动作
            with torch.inference_mode():
                print(joint_positions)
                actions = self.policy.step(
                    proprio=joint_positions,
                    images=images,
                    text_embeds=self.lang_embeddings 
                ).squeeze(0).cpu().numpy()  # [chunk_size, 14]
            
            # 构建响应
            response = robot_control_pb2.RobotAction()
            response.action_length = len(actions)
            print(f"Action length: {response.action_length}")
            print(f"Actions: {actions}")
            for action in actions:
                joint_action = robot_control_pb2.JointAction()
                joint_action.positions.extend(action.tolist())
                response.joint_actions.append(joint_action)
            
            inference_time = time.time() - start_time
            print(f"Cloud inference completed in {inference_time:.3f}s, returned {len(actions)} actions")
            
            return response
            
        except Exception as e:
            print(f"Error in GetAction: {e}")
            import traceback
            traceback.print_exc()
            context.set_code(grpc.StatusCode.INTERNAL)
            context.set_details(f"Inference error: {str(e)}")
            raise e
            return robot_control_pb2.RobotAction()

    
    def UpdateStatus(self, request, context):
        """处理状态更新"""
        print(f"Status update from {request.robot_id}: {request.status} - {request.message}")
        response = robot_control_pb2.StatusResponse()
        response.success = True
        response.message = "Status received"
        return response


def serve(args):
    """启动 gRPC 服务器"""
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=10))
    robot_control_pb2_grpc.add_RobotControlServiceServicer_to_server(
        RobotControlServicer(args), server
    )
    
    listen_addr = f'[::]:{args.port}'
    server.add_insecure_port(listen_addr)
    server.start()
    
    print(f"Robot control gRPC server started on port {args.port}")
    print(f"Server address: {listen_addr}")
    
    try:
        while True:
            time.sleep(86400)  # 保持服务器运行
    except KeyboardInterrupt:
        print("Shutting down server...")
        server.stop(0)


def get_arguments():
    parser = argparse.ArgumentParser(description='Robot Control Cloud Inference Server')
    
    parser.add_argument('--port', type=int, default=50051,
                        help='gRPC server port')
    parser.add_argument('--config_path', type=str, default="configs/base.yaml", 
                        help='Path to the config file')
    parser.add_argument('--pretrained_model_name_or_path', type=str, required=True, 
                        help='Name or path to the pretrained model')
    parser.add_argument('--lang_embeddings_path', type=str, required=True, 
                        help='Path to the pre-encoded language instruction embeddings')
    parser.add_argument('--ctrl_freq', type=int, default=25,
                        help='Control frequency')
    
    return parser.parse_args()


if __name__ == '__main__':
    # import pdb;pdb.set_trace()  # 调试用
    args = get_arguments()
    serve(args)
