"""全局配置：移动底盘 + 机械臂场景几何、运动学、导航地图、颜色 HSV 阈值。"""

# ---------- 场景几何（与 scene.xml 保持一致） ----------
GROUND = 0.0            # 地面高度
BLOCK_HALF = 0.03       # 积木半边长（积木边长 0.06）
BLOCK_TOP = GROUND + 2 * BLOCK_HALF    # 积木顶面高度 = 0.06（地面放置）
PLACE_POS = (-0.45, 0.55)              # 绿色放置区中心 (x, y)（地面）
PLACE_RADIUS = 0.19     # 绿色圆盘半径；容纳三块方块的独立落点
PLACE_SUCCESS_RADIUS = 0.16            # 方块中心须留在圆盘内部
PLACE_TARGET_TOL = 0.055               # 方块中心到指定落点的容差
PLACE_DISC_TOP = 0.004  # scene.xml: 圆盘中心 z=0.002，半厚=0.002
PLACE_RELEASE_CLEARANCE = 0.018  # 在盘面上方18 mm松爪，为末端跟踪误差保留净空
AUTO_DROP_OFFSETS = {
    "red": (-0.10, -0.06),
    # 东侧紧邻固定障碍；蓝块改放圆盘南侧，保留三块间距并为加宽底盘
    # 留出真实可达的停车扇区。
    "blue": (0.0, -0.08),
    "yellow": (0.0, 0.11),
}

# ---------- 固定障碍物（与 scene.xml 一致：中心 x, y, 半宽 x, 半宽 y） ----------
OBS = [
    (0.35, -0.30, 0.09, 0.09),
    (-0.15, 0.45, 0.07, 0.12),
    (0.60, 0.25, 0.10, 0.08),
]

# ---------- 移动底盘（四个接地驱动轮，差速滑移转向） ----------
# 外形参考小型四轮独立驱动移动操作平台；轮胎碰撞半径与 scene.xml 一致。
CHASSIS_HALF_W = 0.21    # 车体半长（x），车体长度 0.42 m
CHASSIS_HALF_D = 0.14    # 车体半宽（y），车体宽度 0.28 m
CHASSIS_CENTER_Z = 0.145 # 车身碰撞箱中心相对chassis坐标系的高度
CHASSIS_HALF_H = 0.045   # 车身碰撞箱半高（车身顶面为0.190 m）
CHASSIS_TOP_Z = CHASSIS_CENTER_Z + CHASSIS_HALF_H
WHEEL_RADIUS = 0.054     # 轮胎有效滚动半径（碰撞椭球 x/z 半轴）
WHEEL_X = 0.16           # 车体中心到前/后轮中心的半轴距
WHEEL_Y = 0.18           # 车体中心到左/右轮中心的半轮距
ROBOT_RADIUS = 0.30      # 含四轮外廓的栅格规划近似半径

# ---------- 转向标定与论文工况 ----------
# 这些量同时供诊断、标定、论文图和在线限速使用，避免不同脚本各写一套
# 数值后发生“图中工况”和“控制器工况”不一致。
TASK_TIMESTEP_S = 0.002
REFERENCE_TIMESTEP_S = 0.0005
PERSISTENT_CONTACT_LOSS_S = 0.010
STANDARD_TURN_RADIUS_M = 0.40
STANDARD_TURN_YAW_RPS = 0.35
STANDARD_TURN_LINEAR_MPS = STANDARD_TURN_RADIUS_M * STANDARD_TURN_YAW_RPS
TIGHT_TURN_RADIUS_M = 0.20
TIGHT_TURN_YAW_RPS = 0.60
TIGHT_TURN_LINEAR_MPS = TIGHT_TURN_RADIUS_M * TIGHT_TURN_YAW_RPS
PIVOT_STRESS_YAW_RPS = 0.60

# 带载转向包线：臂收拢时保留0.65 rad/s任务上限；水平伸距进入前伸区后
# 平滑收紧到0.55--0.50 rad/s。U-B4速度档在此包线上继续按比例缩放。
TASK_TURN_LIMIT_RPS = 0.65
LOADED_FORWARD_TURN_LIMIT_RPS = 0.55
LOADED_FULL_EXTENSION_TURN_LIMIT_RPS = 0.50

# ---------- 机械臂运动学（臂基座装在底盘上，参数相对臂基座） ----------
ARM_OFFSET = (0.0, 0.0, 0.29)   # 肩部相对底盘中心的位置（IK实时读取）
L1 = 0.28                 # 上臂长度（肩→肘）
L2 = 0.24                 # 前臂长度（肘→腕）
TOOL_OFFSET = 0.062       # 腕关节 → MJCF grip_site 沿局部-z的距离
GRIPPER_MAX_TRAVEL = 0.050  # tendon总行程；宽开口夹爪在接触前仍保留闭合余量
ARM_REACH = L1 + L2       # 臂最大水平可达半径
# 导航"停靠距离"：车停下后目标方块到臂基座的水平距离。
# 0.38 m名义停距给0.52 m臂展和约6.7 cm携物停车带预留低位IK裕量；
# 圆形车体近似下仍有约3 cm实体净空，实际停车后还会再次检查净空。
STOP_DISTANCE = 0.38
PARKING_STANDOFFS = (0.38, 0.40, 0.42)

# ---------- 抓取动作参数 ----------
GRASP_CLEARANCE = 0.004  # grip_site高于物块中心4 mm，使指垫底部不蹭地
LIFT_Z = 0.24             # grip_site抬升/转运高度
HOME_ARM = (0.27, 0.0, 0.27)  # 任务结束安全位（相对臂基座）
CARRY_FRONT = 0.20        # 转运/收臂时物块在支承多边形内的名义前伸

# ---------- 导航地图（A* 栅格） ----------
MAP_XYMIN = (-1.4, -1.4)
MAP_XYMAX = (1.4, 1.4)
MAP_RES = 0.02            # 栅格分辨率（米/格）
OBS_INFLATE = 0.04        # 障碍额外膨胀（安全距）

# ---------- 相机（FREE 模式：lookat + 球坐标；垂直俯视） ----------
CAM_LOOKAT = (0.0, 0.0, 0.10)   # 相机注视点
CAM_DISTANCE = 2.40              # 相机到注视点距离
CAM_AZIMUTH = -90.0              # 方位角（垂直俯视时影响不大）
CAM_ELEVATION = -85.0            # 俯仰角（接近垂直俯视，顶面可见）

# ---------- 颜色 HSV 阈值（OpenCV H∈[0,179]，每个颜色可多个区间） ----------
COLORS = {
    "red":    [((0,   70, 60), (12, 255, 255)),
               ((168, 70, 60), (180, 255, 255))],
    "blue":   [((95,  70, 60), (130, 255, 255))],
    "yellow": [((18,  70, 60), (38,  255, 255))],
    "green":  [((40,  80, 60), (85,  255, 255))],
}
MIN_BLOB_AREA = 30        # 最小轮廓面积（像素），过滤噪点

# 指令解析
COLOR_WORDS = {"红": "red", "红色": "red", "蓝": "blue", "蓝色": "blue",
               "黄": "yellow", "黄色": "yellow", "red": "red",
               "blue": "blue", "yellow": "yellow"}
ZONE_WORDS = {"绿": "green", "绿色": "green", "绿区": "green",
              "green": "green"}
