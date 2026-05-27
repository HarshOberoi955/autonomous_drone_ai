import pybullet as p
import pybullet_data
import time
import cv2
import numpy as np
from ultralytics import YOLO

# ==========================================
# 0. AI BRAIN & CUSTOM DRONE MODEL (URDF)
# ==========================================
# Load the pre-trained Neural Network
model = YOLO('yolov8n.pt')

urdf_string = """<?xml version="1.0" ?>
<robot name="quadcopter">
  <material name="black"><color rgba="0.2 0.2 0.2 1"/></material>
  <material name="blue"><color rgba="0 0.3 1 0.8"/></material>
  <material name="red"><color rgba="1 0.1 0.1 0.8"/></material>

  <link name="base_link">
    <visual>
      <geometry><box size="0.3 0.3 0.05"/></geometry>
      <material name="black"/>
    </visual>
    <collision>
      <geometry><box size="0.3 0.3 0.05"/></geometry>
    </collision>
    <inertial>
      <mass value="1.0"/>
      <inertia ixx="0.01" ixy="0.0" ixz="0.0" iyy="0.01" iyz="0.0" izz="0.02"/>
    </inertial>
  </link>

  <link name="prop_fl">
    <visual><geometry><cylinder radius="0.12" length="0.01"/></geometry><material name="red"/></visual>
    <inertial><mass value="0.01"/><inertia ixx="0.0001" ixy="0" ixz="0" iyy="0.0001" iyz="0" izz="0.0001"/></inertial>
  </link>
  <joint name="j_fl" type="continuous"><parent link="base_link"/><child link="prop_fl"/><origin xyz="0.15 0.15 0.05"/><axis xyz="0 0 1"/></joint>

  <link name="prop_fr">
    <visual><geometry><cylinder radius="0.12" length="0.01"/></geometry><material name="red"/></visual>
    <inertial><mass value="0.01"/><inertia ixx="0.0001" ixy="0" ixz="0" iyy="0.0001" iyz="0" izz="0.0001"/></inertial>
  </link>
  <joint name="j_fr" type="continuous"><parent link="base_link"/><child link="prop_fr"/><origin xyz="0.15 -0.15 0.05"/><axis xyz="0 0 1"/></joint>

  <link name="prop_bl">
    <visual><geometry><cylinder radius="0.12" length="0.01"/></geometry><material name="blue"/></visual>
    <inertial><mass value="0.01"/><inertia ixx="0.0001" ixy="0" ixz="0" iyy="0.0001" iyz="0" izz="0.0001"/></inertial>
  </link>
  <joint name="j_bl" type="continuous"><parent link="base_link"/><child link="prop_bl"/><origin xyz="-0.15 0.15 0.05"/><axis xyz="0 0 1"/></joint>

  <link name="prop_br">
    <visual><geometry><cylinder radius="0.12" length="0.01"/></geometry><material name="blue"/></visual>
    <inertial><mass value="0.01"/><inertia ixx="0.0001" ixy="0" ixz="0" iyy="0.0001" iyz="0" izz="0.0001"/></inertial>
  </link>
  <joint name="j_br" type="continuous"><parent link="base_link"/><child link="prop_br"/><origin xyz="-0.15 -0.15 0.05"/><axis xyz="0 0 1"/></joint>
</robot>
"""

with open("quadcopter.urdf", "w") as f:
    f.write(urdf_string)

# ==========================================
# 1. SETUP SIMULATION WORLD
# ==========================================
physicsClient = p.connect(p.GUI)
p.setAdditionalSearchPath(pybullet_data.getDataPath())
p.setGravity(0, 0, -9.81)
planeId = p.loadURDF("plane.urdf")

# Spawn Drone
startPos = [0, 0, 5]
startOrientation = p.getQuaternionFromEuler([0, 0, 0])
droneId = p.loadURDF("quadcopter.urdf", startPos, startOrientation)

# Spawn Target (Giant upright teddy bear, 2 meters in front)
bear_orientation = p.getQuaternionFromEuler([1.57, 0, 0]) 
# The Medium Bear!
obstacleId = p.loadURDF("teddy_vhacd.urdf", [6, 0, 1], baseOrientation=bear_orientation, globalScaling=8, useFixedBase=True)

target_z = 2
prop_angle = 0.0 

# Disable physical joint motors to stop all vibrations
p.setJointMotorControlArray(droneId, [0, 1, 2, 3], p.VELOCITY_CONTROL, forces=[0, 0, 0, 0])

frame_counter = 0
auto_yaw_command = 0
auto_pitch_command =0

chase_angle = 0

# ==========================================
# MAIN LOOP
# ==========================================
while True:
    # --- 1. SENSE (Read Physics) ---
    frame_counter += 1
    pos, ori = p.getBasePositionAndOrientation(droneId)
    euler = p.getEulerFromQuaternion(ori)
    current_roll, current_pitch = euler[0], euler[1]

    linear_vel, angular_vel = p.getBaseVelocity(droneId)
    current_z, z_vel = pos[2], linear_vel[2]

    rot_matrix = np.array(p.getMatrixFromQuaternion(ori)).reshape(3, 3)
    local_angular_vel = rot_matrix.T.dot(angular_vel)

    # 3D Camera Follower
    p.resetDebugVisualizerCamera(cameraDistance=4, cameraYaw=45, cameraPitch=-30, cameraTargetPosition=pos)
    
    yaw = euler[2]
    gimbal_rot = np.array([
        [np.cos(yaw), -np.sin(yaw), 0],
        [np.sin(yaw),  np.cos(yaw), 0],
        [0,            0,           1]
    ])
    
    camera_offset = np.array([0.5, 0, 0])
    camera_pos = pos + gimbal_rot.dot(camera_offset)
    target_offset = np.array([10, 0, 0])
    target_pos = pos + gimbal_rot.dot(target_offset)
    up_vector = np.array([0, 0, 1]) # Lock camera strictly to the horizon

    view_matrix = p.computeViewMatrix(camera_pos, target_pos, up_vector)
    proj_matrix = p.computeProjectionMatrixFOV(fov=60, aspect=1, nearVal=0.1, farVal=100)

    # UPGRADED TO 480p RESOLUTION
    width, height, rgbImg, depthImg, segImg = p.getCameraImage(480, 480, view_matrix, proj_matrix)
    rgb_array = np.reshape(rgbImg, (height, width, 4)).astype(np.uint8)
    bgr_array = cv2.cvtColor(rgb_array, cv2.COLOR_RGBA2BGR)
    
    # --- FRAME SKIPPING WITH MEMORY ---
    if frame_counter % 5 == 0:
        results = model.predict(bgr_array, verbose=False)
        display_img = bgr_array.copy() 
        
        if len(results[0].boxes) > 0:
            box = results[0].boxes[0]
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])
            cls_name = model.names[int(box.cls[0])]
            
            if conf > 0.01: 
                cv2.rectangle(display_img, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(display_img, f"{cls_name} {conf:.2f}", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                
                cx = x1 + ((x2 - x1) // 2)
                cy = y1 + ((y2 - y1) // 2)
                cv2.circle(display_img, (cx, cy), 4, (255, 0, 0), -1)

                # Target Lock (Yaw)
                # Target Lock (Yaw) - Center is now 240!
                pixel_error_x = cx - 240
                # Target Lock (Yaw) - Smooth and Clamped!
                pixel_error_x = cx - 240
                if abs(pixel_error_x) > 2:
                    Kp_vision = 0.01  # Lower sensitivity for smoother turning
                    raw_yaw = -(pixel_error_x * Kp_vision)
                    
                    # SPEED LIMIT: Force the drone to turn slowly and smoothly (Max 0.3)
                    auto_yaw_command = max(-0.3, min(raw_yaw, 0.3)) 
                else:
                    auto_yaw_command = 0.0

                # 2. NEW: TUNED ACTIVE BRAKING MATH FOR 480p
                box_area = (x2 - x1) * (y2 - y1)
                
                # Read the drone's physical speedometer and calculate forward speed
                current_yaw = euler[2]
                forward_speed = (linear_vel[0] * np.cos(current_yaw)) + (linear_vel[1] * np.sin(current_yaw))
                
                if box_area < 15000:
                    auto_pitch_command = 0.20   # Far away: Accelerate
                elif box_area < 90000:
                    auto_pitch_command = -1.0   # Danger zone: Hard brake!
                else:
                    # Target Reached! The "Anti-Drift" Hover.
                    # Instead of pitching to 0.0, actively pitch against our forward speed!
                    auto_pitch_command = -forward_speed * 0.4
                    
                    # Clamp the brake so the drone doesn't accidentally do a backflip
                    auto_pitch_command = max(-0.5, min(auto_pitch_command, 0.5))

        else:
            auto_pitch_command = 0.0
            auto_yaw_command = 0.5

    if 'display_img' in locals():
        cv2.imshow("Drone FPV", display_img)
        
    if cv2.waitKey(1) & 0xFF == 27: 
        break

    # --- 3. ACT (Controls & PID Flight Controller) ---
    keys = p.getKeyboardEvents()
    target_pitch = 0.0
    target_roll = 0.0
    manual_yaw_command = 0.0  
    
    if 'ai_enabled' not in locals(): ai_enabled = True 
    if ord('t') in keys: ai_enabled = True
    if ord('y') in keys: ai_enabled = False
    
    if p.B3G_UP_ARROW in keys: target_z += 0.05
    if p.B3G_DOWN_ARROW in keys: target_z -= 0.15
    target_z = max(0.2, min(target_z, 15.0))
        
    if ord('w') in keys: target_pitch = 0.5
    if ord('s') in keys: target_pitch = -0.5
    if ord('a') in keys: target_roll = -0.5
    if ord('d') in keys: target_roll = 0.5
    if ord('q') in keys: manual_yaw_command = 2.0
    if ord('e') in keys: manual_yaw_command = -2.0

    # Let AI override forward flight!
    if ai_enabled == True:
        target_pitch = auto_pitch_command

    # Thrust Math
    thrust = 9.81 + (5.0 * (target_z - current_z)) - (2.0 * z_vel)
    thrust = max(0.0, min(thrust, 20.0)) 

    # Animate Propellers Visually
    prop_speed = thrust * 0.05 
    prop_angle += prop_speed
    p.resetJointState(droneId, 0, prop_angle)   
    p.resetJointState(droneId, 1, -prop_angle)  
    p.resetJointState(droneId, 2, -prop_angle)  
    p.resetJointState(droneId, 3, prop_angle)   

    # PID Torques
    pitch_torque = (1.0 * (target_pitch - current_pitch)) - (0.5 * local_angular_vel[1])
    roll_torque = (1.0 * (target_roll - current_roll)) - (0.5 * local_angular_vel[0])
    
    if manual_yaw_command != 0.0:
        yaw_torque = manual_yaw_command - (0.5 * local_angular_vel[2]) 
    elif ai_enabled == True:
        safe_auto_yaw = max(-0.5, min(auto_yaw_command, 0.5))
        yaw_torque = safe_auto_yaw - (0.2 * local_angular_vel[2])   
    else:
        yaw_torque = 0.0 - (0.5 * local_angular_vel[2])                

    pitch_torque = max(-0.5, min(pitch_torque, 0.5))
    roll_torque = max(-0.5, min(roll_torque, 0.5))
    yaw_torque = max(-0.5, min(yaw_torque, 0.5))

    # Apply forces
    p.applyExternalForce(droneId, -1, [0, 0, thrust], [0, 0, 0], p.LINK_FRAME)
    p.applyExternalTorque(droneId, -1, [roll_torque, pitch_torque, yaw_torque], p.LINK_FRAME)
    
    chase_angle += 0.003

    bear_x = 4 + (4 * np.cos(chase_angle))
    bear_y = 4 * np.sin(chase_angle)

    p.resetBasePositionAndOrientation(obstacleId, [bear_x, bear_y, 1], bear_orientation)

    p.stepSimulation()
    time.sleep(1./240.)

# Safely close when loop breaks
p.disconnect()
cv2.destroyAllWindows()