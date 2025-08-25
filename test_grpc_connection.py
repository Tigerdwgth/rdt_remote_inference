#!/usr/bin/env python3
"""
gRPC 连接测试脚本 - 支持从ROS topic获取观察数据
"""

import argparse
import time
import numpy as np
import cv2
import grpc
from collections import deque
import threading

# ROS imports
import rospy
from cv_bridge import CvBridge
from sensor_msgs.msg import Image, JointState

import robot_control_pb2
import robot_control_pb2_grpc


class ROSDataCollector:
    """从ROS topic收集机器人观察数据"""
    def __init__(self, args):
        self.args = args
        self.bridge = CvBridge()
        
        # 数据缓冲区
        self.img_front_deque = deque(maxlen=100)
        self.img_left_deque = deque(maxlen=100)
        self.img_right_deque = deque(maxlen=100)
        self.puppet_arm_left_deque = deque(maxlen=100)
        self.puppet_arm_right_deque = deque(maxlen=100)
        
        # 初始化ROS节点和订阅器
        self.init_ros()
        
    def init_ros(self):
        """初始化ROS节点和订阅器"""
        rospy.init_node('grpc_test_client', anonymous=True)
        
        # 订阅图像话题
        rospy.Subscriber(self.args.img_front_topic, Image, self.img_front_callback, queue_size=10)
        rospy.Subscriber(self.args.img_left_topic, Image, self.img_left_callback, queue_size=10)
        rospy.Subscriber(self.args.img_right_topic, Image, self.img_right_callback, queue_size=10)
        
        # 订阅关节状态话题
        rospy.Subscriber(self.args.puppet_arm_left_topic, JointState, self.puppet_arm_left_callback, queue_size=10)
        rospy.Subscriber(self.args.puppet_arm_right_topic, JointState, self.puppet_arm_right_callback, queue_size=10)
        
        print("ROS topics subscribed successfully!")
        
    def img_front_callback(self, msg):
        self.img_front_deque.append(msg)
        
    def img_left_callback(self, msg):
        self.img_left_deque.append(msg)
        
    def img_right_callback(self, msg):
        self.img_right_deque.append(msg)
        
    def puppet_arm_left_callback(self, msg):
        self.puppet_arm_left_deque.append(msg)
        
    def puppet_arm_right_callback(self, msg):
        self.puppet_arm_right_deque.append(msg)
        
    def get_latest_data(self):
        """获取最新的观察数据"""
        # 检查是否有足够的数据
        if (len(self.img_front_deque) == 0 or len(self.img_left_deque) == 0 or 
            len(self.img_right_deque) == 0 or len(self.puppet_arm_left_deque) == 0 or 
            len(self.puppet_arm_right_deque) == 0):
            return None
            
        # 获取最新图像
        images = {}
        try:
            img_front = self.bridge.imgmsg_to_cv2(self.img_front_deque[-1], 'bgr8')
            img_left = self.bridge.imgmsg_to_cv2(self.img_left_deque[-1], 'bgr8')
            img_right = self.bridge.imgmsg_to_cv2(self.img_right_deque[-1], 'bgr8')
            
            images['cam_high'] = img_front
            images['cam_left_wrist'] = img_left
            images['cam_right_wrist'] = img_right
        except Exception as e:
            print(f"Error converting images: {e}")
            return None
            
        # 获取最新关节位置
        try:
            left_joints = list(self.puppet_arm_left_deque[-1].position)
            right_joints = list(self.puppet_arm_right_deque[-1].position)
            joint_positions = np.array(left_joints + right_joints)
        except Exception as e:
            print(f"Error getting joint positions: {e}")
            return None
            
        return {
            'images': images,
            'joint_positions': joint_positions
        }


def test_grpc_connection_with_ros_data(stub,server_address, use_ros_data=False, ros_collector=None):
    """使用ROS数据或虚拟数据测试与云端推理服务的连接"""
    try:
        # 创建连接

        # 创建测试请求
        request = robot_control_pb2.RobotState()
        
        if use_ros_data and ros_collector:
            print("Waiting for ROS data...")
            # 等待获取ROS数据
            start_time = time.time()
            while True:
                data = ros_collector.get_latest_data()
                if data is not None:
                    break
                if time.time() - start_time > 10:  # 10秒超时
                    print("❌ Timeout waiting for ROS data")
                    return False
                # rospy.sleep(0.1)
                
            print("✓ Got ROS data successfully!")
            
            # 使用真实的关节位置
            request.joint_positions.extend(data['joint_positions'].tolist())
            
            # 使用真实的图像数据
            for camera_name, img_array in data['images'].items():
                _, img_encoded = cv2.imencode('.jpg', img_array)
                img_data = robot_control_pb2.ImageData()
                img_data.camera_name = camera_name
                img_data.image_data = img_encoded.tobytes()
                img_data.height, img_data.width = img_array.shape[:2]
                request.images.append(img_data)
                
        else:
            print("Using dummy data for testing...")
            # 使用虚拟数据（原有逻辑）
            test_joint_positions = np.zeros(14)
            request.joint_positions.extend(test_joint_positions.tolist())
            
            # 添加虚拟图像数据
            dummy_image = np.zeros((480, 640, 3), dtype=np.uint8)
            _, img_encoded = cv2.imencode('.jpg', dummy_image)
            
            camera_names = ['cam_high', 'cam_right_wrist', 'cam_left_wrist']
            for camera_name in camera_names:
                img_data = robot_control_pb2.ImageData()
                img_data.camera_name = camera_name
                img_data.image_data = img_encoded.tobytes()
                img_data.height, img_data.width = 480, 640
                request.images.append(img_data)
        
        request.timestamp = int(time.time() * 1000)
        
        # 发送请求
        start_time = time.time()
        response = stub.GetAction(request)
        inference_time = time.time() - start_time
        
        print(f"✓ Connection successful!")
        print(f"✓ Inference time: {inference_time:.3f}s")
        print(f"✓ Received {len(response.joint_actions)} actions")
        
        if len(response.joint_actions) > 0:
            first_action = response.joint_actions[0]
            print(f"✓ First action shape: {len(first_action.positions)}")
        
        # 测试状态更新
        status_request = robot_control_pb2.StatusUpdate()
        status_request.robot_id = "test_robot"
        status_request.status = "testing"
        status_request.message = "gRPC connection test"
        
        status_response = stub.UpdateStatus(status_request)
        if status_response.success:
            print("✓ Status update successful!")
        
        print("\n🎉 All tests passed! gRPC connection is working properly.")
        return True
        
    except grpc.RpcError as e:
        print(f"❌ gRPC error: {e}")
        print(f"   Status code: {e.code()}")
        print(f"   Details: {e.details()}")
        return False
    except Exception as e:
        print(f"❌ Connection error: {e}")
        return False


def test_grpc_connection(server_address):
    """测试与云端推理服务的连接（保持向后兼容）"""
    return test_grpc_connection_with_ros_data(server_address, use_ros_data=False)


def main():
    parser = argparse.ArgumentParser(description='Test gRPC connection to cloud inference server')
    parser.add_argument('--server_address', type=str, required=True,
                        help='Cloud server address (e.g., "192.168.1.100:50051")')
    parser.add_argument('--use_ros_data', action='store_true',
                        help='Use real ROS data instead of dummy data', default=False)
    
    # ROS topic arguments
    parser.add_argument('--img_front_topic', type=str, default='/camera_f/color/image_raw',
                        help='Front camera topic')
    parser.add_argument('--img_left_topic', type=str, default='/camera_l/color/image_raw',
                        help='Left camera topic')
    parser.add_argument('--img_right_topic', type=str, default='/camera_r/color/image_raw',
                        help='Right camera topic')
    parser.add_argument('--puppet_arm_left_topic', type=str, default='/puppet/joint_left',
                        help='Left arm joint state topic')
    parser.add_argument('--puppet_arm_right_topic', type=str, default='/puppet/joint_right',
                        help='Right arm joint state topic')
    
    args = parser.parse_args()
    
    print("Robot Control gRPC Connection Test")
    print("==================================")
    
    ros_collector = None
    
    if args.use_ros_data:
        print("Initializing ROS data collector...")
        try:
            ros_collector = ROSDataCollector(args)
            print("✓ ROS data collector initialized successfully!")
            
            # 等待一下让ROS订阅器准备就绪
            print("Waiting for ROS topics to be ready...")
            # time.sleep(2)
            channel = grpc.insecure_channel(args.server_address)
            stub = robot_control_pb2_grpc.RobotControlServiceStub(channel)
            
        except Exception as e:
            print(f"❌ Failed to initialize ROS: {e}")
            print("   Make sure ROS is running and topics are available")
            return
    for i in range(100):
        success = test_grpc_connection_with_ros_data(
            stub=stub,
            server_address=args.server_address, 
            use_ros_data=args.use_ros_data, 
            ros_collector=ros_collector
        )
    
    if success:
        if args.use_ros_data:
            print("\n✅ Ready to run robot client with real ROS data!")
        else:
            print("\n✅ Ready to run robot client with this server!")
    else:
        print("\n❌ Please check your server configuration and try again.")


if __name__ == '__main__':
    main()
