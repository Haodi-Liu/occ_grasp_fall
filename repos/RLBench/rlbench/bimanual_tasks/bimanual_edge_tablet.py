"""
BimanualEdgeTablet - 平板电脑边缘悬空抓取任务 (Held-out)

策略类型: 1 (EdgeHang)
四阶段执行：PreManipulation -> Grasp -> ClearPath -> Lift
"""

from typing import List, Dict, Tuple
from collections import defaultdict
import logging
import numpy as np

from pyrep.objects.shape import Shape
from pyrep.objects.dummy import Dummy
from pyrep.objects.object import Object
from pyrep.errors import ConfigurationPathError
from pyrep.const import ConfigurationPathAlgorithms as Algos
from rlbench.backend.conditions import Condition, GraspedCondition
from rlbench.backend.task import BimanualTask
from rlbench.backend.robot import BimanualRobot


# ============================================================
# 常量定义（基于 headless 实测按 Rollout-Guided Lenient 原则校准，单位 m）
# ============================================================

# 物理体 Tablet_phy: 193.42 (X) x 126.03 (Y) x 12.29 (Z) mm（调平斜边单凸包，视觉 193.42 x 125.82 x 12.30 mm） (Held-out)
# - Phase 1 悬挑: 初态 -0.055 m，实测推至落稳 0.0328–0.0359 m;
#   阈值 0.025 m 在保证悬空可抓的同时留出 ~8 mm 宽松余量。
# - Phase 2 紧抓: 实测闭合 jp0=0.0020..0.0054, jp1=0.0054..0.0096, gap=0.0108..0.0116 m，
#   围绕斜边抓取区厚度 (~9.8–11.2 mm) 校准放宽至 jp in [-0.002, 0.018], gap in [0.005, 0.020]。
# - Phase 3 清道: 停靠推点距离 d_parked=0.123–0.124 m，退让终点 d_end=0.292–0.293 m（演示净距 27.0–30.4 mm，0 碰撞）；
#   SE(3) 扫描显示 0.195 m 内仍有碰撞、>=0.230 m 后全程稳定保有 >=10 mm 无碰净距，故阈值校准为 0.230 m（高于停靠 +106 mm 且较演示终点留 ~62 mm 宽松裕度）。
# - Phase 4 抬起: 目标质心 Z >= 1.000 m（台面 0.851 m，演示可达 ~1.108–1.166 m）。
EDGE_MIN_OVERHANG = 0.025
CLEAR_PATH_MIN_DISTANCE = 0.230
LIFT_MIN_HEIGHT = 1.000

STRATEGY_NAMES = {
    1: "EdgeHang",      # 边缘悬空抓取
    2: "WallLever",     # 靠墙撬起
    3: "PressTilt",     # 按压翘起
}

PHASE_NAMES = {
    1: "PreManipulation",  # 预操作：推平板到边缘
    2: "Grasp",            # 抓取：抓住悬空部分
    3: "ClearPath",        # 清道：辅助臂移开
    4: "Lift",             # 拿起：抬起平板
    5: "Complete",         # 四阶段全部完成
}


# ============================================================
# 阶段成功条件类
# ============================================================

class EdgeOverhangCondition(Condition):
    """
    边缘悬空条件：检查平板电脑是否悬空在支撑边缘外侧且处于稳定状态。

    判断逻辑（使用相对坐标系）：
    1. 获取 tablet_edge 相对于 box_edge 坐标系的位置
    2. 标记悬挑量 = -relative_y（相对 y 为负表示超出支撑前沿；不是累计推动位移）
    3. 条件满足：悬空量 > min_overhang 且平板速度低于阈值并保持稳定

    坐标系说明：
    - 初态 tablet_edge 和 box_edge 姿态相同
    - 在 box_edge 坐标系下，tablet_edge 初始时 y > 0（平板在平台上）
    - 推出后 tablet_edge 相对 y 变为负值
    """

    def __init__(self,
                 target_object: Shape,
                 box_edge_dummy: Dummy,
                 obj_edge_dummy: Dummy,
                 min_overhang: float = EDGE_MIN_OVERHANG,
                 velocity_threshold: float = 0.02,
                 required_stable_frames: int = 5):
        self.target_object = target_object
        self.box_edge_dummy = box_edge_dummy
        self.obj_edge_dummy = obj_edge_dummy
        self.min_overhang = min_overhang
        self.velocity_threshold = velocity_threshold
        self.required_stable_frames = required_stable_frames
        self.stable_count = 0

    def condition_met(self):
        relative_pos = self.obj_edge_dummy.get_position(relative_to=self.box_edge_dummy)
        overhang = -relative_pos[1]
        overhang_met = overhang > self.min_overhang

        if not overhang_met:
            self.stable_count = 0
            return False, False

        linear_vel, angular_vel = self.target_object.get_velocity()
        total_vel = np.linalg.norm(linear_vel) + np.linalg.norm(angular_vel) * 0.1

        if total_vel < self.velocity_threshold:
            self.stable_count += 1
        else:
            self.stable_count = 0

        is_stable = self.stable_count >= self.required_stable_frames
        return overhang_met and is_stable, False

    def reset(self):
        self.stable_count = 0


def _is_tight_tablet_grasp(gripper, target_handle: int) -> bool:
    """检查夹爪是否双侧紧贴夹持平板电脑（允许轻微偏心夹持，排除隔空吸附或单指卡住留缝）。"""
    if not any(obj.get_handle() == target_handle for obj in gripper.get_grasped_objects()):
        return False
    jp = gripper.get_joint_positions()
    if len(jp) < 2:
        return False
    gap = jp[0] + jp[1]
    return (-0.002 <= jp[0] <= 0.018
            and -0.002 <= jp[1] <= 0.018
            and 0.005 <= gap <= 0.020)


class StableGraspCondition(Condition):
    """
    稳定抓取条件：检查目标平板电脑是否被指定夹爪双侧紧贴并稳定抓住。

    成功条件：
    1. 目标平板被指定夹爪紧贴抓取
    2. 平板线速度与角速度加权和低于阈值且维持指定帧数
    """

    def __init__(self,
                 gripper,
                 target_object: Shape,
                 velocity_threshold: float = 0.01,
                 required_stable_frames: int = 5):
        self.gripper = gripper
        self.target_object = target_object
        self.velocity_threshold = velocity_threshold
        self.required_stable_frames = required_stable_frames
        self.stable_count = 0
        self._target_handle = target_object.get_handle()

    def condition_met(self):
        is_grasped = _is_tight_tablet_grasp(self.gripper, self._target_handle)
        if not is_grasped:
            self.stable_count = 0
            return False, False

        linear_vel, angular_vel = self.target_object.get_velocity()
        total_vel = np.linalg.norm(linear_vel) + np.linalg.norm(angular_vel) * 0.1

        if total_vel < self.velocity_threshold:
            self.stable_count += 1
        else:
            self.stable_count = 0

        is_stable = self.stable_count >= self.required_stable_frames
        return is_grasped and is_stable, False

    def reset(self):
        self.stable_count = 0


class ClearPathCondition(Condition):
    """
    清道条件：检查辅助臂是否已松开并移开至不阻碍抓取臂抬起的距离。

    成功条件：
    1. 辅助臂夹爪未抓住物体
    2. 辅助臂末端 tip 与平板物理原点距离 >= min_clearance
    """

    def __init__(self,
                 aux_gripper,
                 target_object: Shape,
                 aux_tip_dummy: Dummy,
                 lift_waypoints: List[Dummy] = None,
                 min_clearance: float = CLEAR_PATH_MIN_DISTANCE):
        self.aux_gripper = aux_gripper
        self.target_object = target_object
        self.aux_tip_dummy = aux_tip_dummy
        self.lift_waypoints = lift_waypoints or []
        self.min_clearance = min_clearance

    def condition_met(self):
        if len(self.aux_gripper.get_grasped_objects()) > 0:
            return False, False

        aux_tip_pos = np.array(self.aux_tip_dummy.get_position())
        target_pos = np.array(self.target_object.get_position())
        distance_to_target = np.linalg.norm(aux_tip_pos - target_pos)
        return distance_to_target >= self.min_clearance, False

    def reset(self):
        pass


class LiftedCondition(Condition):
    """抬起条件：检查平板电脑物理原点世界 Z 是否达到目标抬升高度。"""

    def __init__(self, target_object: Shape, min_height: float = LIFT_MIN_HEIGHT):
        self.target_object = target_object
        self.min_height = min_height

    def condition_met(self):
        pos = self.target_object.get_position()
        return pos[2] >= self.min_height, False

    def reset(self):
        pass


class TightGraspCondition(Condition):
    """检查任一夹爪是否双侧紧贴持有目标平板电脑。"""

    def __init__(self, robot: BimanualRobot, target_object: Shape):
        self.robot = robot
        self._target_handle = target_object.get_handle()

    def condition_met(self):
        tight = (
            _is_tight_tablet_grasp(self.robot.right_gripper, self._target_handle)
            or _is_tight_tablet_grasp(self.robot.left_gripper, self._target_handle)
        )
        return tight, False

    def reset(self):
        pass


# ============================================================
# 双臂角色选择器
# ============================================================

class ArmRoleSelector:
    """
    双臂角色选择器：通过选择路径点方案来确定臂角色分配。

    选择策略：
    1. 可行性优先：检查每套方案的 pusher 臂到关键 pusher 路径点是否可达
    2. 成本次优：两套都可行时选择总执行成本更低的方案（pusher 成本权重 1.5x）
    """

    def __init__(self,
                 robot: BimanualRobot,
                 right_tip_name: str = "Panda_rightArm_tip",
                 left_tip_name: str = "Panda_leftArm_tip",
                 position_weight: float = 1.0,
                 orientation_weight: float = 0.5,
                 pusher_cost_weight: float = 1.5):
        self.robot = robot
        self.right_tip_name = right_tip_name
        self.left_tip_name = left_tip_name
        self.position_weight = position_weight
        self.orientation_weight = orientation_weight
        self.pusher_cost_weight = pusher_cost_weight

    def select_scheme(self, waypoint_sets: Dict[str, Dict[str, List[str]]],
                      critical_pusher_indices: List[int] = [0]
                      ) -> Tuple[str, Dict[str, str]]:
        """选择最优的路径点方案并返回 `(scheme_name, role_assignment)`。"""
        try:
            right_feasible, right_reason = self._check_scheme_feasibility(
                'right_grasper', waypoint_sets, critical_pusher_indices
            )
            left_feasible, left_reason = self._check_scheme_feasibility(
                'left_grasper', waypoint_sets, critical_pusher_indices
            )

            logging.info(f"ArmRoleSelector: right_grasper feasible={right_feasible} ({right_reason}), "
                         f"left_grasper feasible={left_feasible} ({left_reason})")

            if right_feasible and not left_feasible:
                logging.info("ArmRoleSelector: Only right_grasper feasible, selecting it")
                return 'right_grasper', {'grasper': 'right', 'pusher': 'left'}

            if left_feasible and not right_feasible:
                logging.info("ArmRoleSelector: Only left_grasper feasible, selecting it")
                return 'left_grasper', {'grasper': 'left', 'pusher': 'right'}

            if not right_feasible and not left_feasible:
                logging.warning("ArmRoleSelector: Both schemes infeasible, move on")

            right_cost = self._compute_scheme_cost('right_grasper', waypoint_sets)
            left_cost = self._compute_scheme_cost('left_grasper', waypoint_sets)

            logging.info(f"ArmRoleSelector: Cost analysis - "
                         f"right_grasper={right_cost:.4f}, left_grasper={left_cost:.4f}")

            if right_cost <= left_cost:
                logging.info("ArmRoleSelector: Selecting right_grasper (lower cost)")
                return 'right_grasper', {'grasper': 'right', 'pusher': 'left'}
            logging.info("ArmRoleSelector: Selecting left_grasper (lower cost)")
            return 'left_grasper', {'grasper': 'left', 'pusher': 'right'}

        except Exception as e:
            logging.warning(f"ArmRoleSelector failed: {e}, using default (right_grasper)")
            return 'right_grasper', {'grasper': 'right', 'pusher': 'left'}

    def _check_scheme_feasibility(self, scheme_name: str,
                                  waypoint_sets: Dict,
                                  critical_pusher_indices: List[int]
                                  ) -> Tuple[bool, str]:
        """检查指定方案的 pusher 臂能否无碰撞到达关键起始路径点。"""
        if scheme_name not in waypoint_sets:
            return False, f"Scheme '{scheme_name}' not defined"

        pusher_wps = waypoint_sets[scheme_name].get('pusher', [])
        if scheme_name == 'right_grasper':
            pusher_arm = self.robot.left_arm
            pusher_arm_name = 'left'
        else:
            pusher_arm = self.robot.right_arm
            pusher_arm_name = 'right'

        for idx in critical_pusher_indices:
            if idx >= len(pusher_wps):
                continue
            wp_name = pusher_wps[idx]
            path_ok, reason = self._check_path_feasibility(pusher_arm, wp_name)
            if not path_ok:
                return False, f"{pusher_arm_name} arm (pusher) cannot reach {wp_name}: {reason}"

        return True, "All checks passed"

    def _check_path_feasibility(self, arm, waypoint_name: str) -> Tuple[bool, str]:
        """使用与实际执行一致的 RRTConnect 参数检查臂到路径点的可达性。"""
        try:
            wp_dummy = Dummy(waypoint_name)
            arm.get_path(
                wp_dummy.get_position(),
                euler=wp_dummy.get_orientation(),
                ignore_collisions=False,
                trials=100,
                max_configs=10,
                trials_per_goal=10,
                algorithm=Algos.RRTConnect
            )
            return True, "Path found"
        except ConfigurationPathError:
            return False, "No collision-free path"
        except Exception as e:
            return False, f"Unexpected error: {e}"

    def _compute_scheme_cost(self, scheme_name: str, waypoint_sets: Dict) -> float:
        """计算方案总执行成本（grasper 成本 + pusher_cost_weight * pusher 成本）。"""
        scheme = waypoint_sets[scheme_name]
        grasper_wps = scheme.get('grasper', [])
        pusher_wps = scheme.get('pusher', [])

        if scheme_name == 'right_grasper':
            grasper_tip = Dummy(self.right_tip_name)
            pusher_tip = Dummy(self.left_tip_name)
        else:
            grasper_tip = Dummy(self.left_tip_name)
            pusher_tip = Dummy(self.right_tip_name)

        grasper_cost = self._compute_waypoint_cost(grasper_tip, grasper_wps)
        pusher_cost = self._compute_waypoint_cost(pusher_tip, pusher_wps)
        total_cost = grasper_cost + self.pusher_cost_weight * pusher_cost

        logging.debug(f"Scheme {scheme_name}: grasper_cost={grasper_cost:.4f}, "
                      f"pusher_cost={pusher_cost:.4f} (×{self.pusher_cost_weight}), "
                      f"total={total_cost:.4f}")
        return total_cost

    def _compute_waypoint_cost(self, tip_dummy: Dummy,
                               waypoint_names: List[str]) -> float:
        """计算当前末端 tip 到指定路径点序列的位置与姿态加权距离成本。"""
        total_cost = 0.0
        tip_pos = np.array(tip_dummy.get_position())
        tip_quat = np.array(tip_dummy.get_quaternion())

        for i, wp_name in enumerate(waypoint_names):
            try:
                wp_dummy = Dummy(wp_name)
                wp_pos = np.array(wp_dummy.get_position())
                wp_quat = np.array(wp_dummy.get_quaternion())
                pos_dist = np.linalg.norm(tip_pos - wp_pos)
                quat_dot = np.abs(np.dot(tip_quat, wp_quat))
                quat_dist = 1.0 - min(quat_dot, 1.0)
                weight = 2.0 if i == 0 else 1.0
                total_cost += (self.position_weight * pos_dist +
                               self.orientation_weight * quat_dist) * weight
            except Exception as e:
                logging.debug(f"Failed to compute cost for {wp_name}: {e}")
        return total_cost


# ============================================================
# 分阶段成功评估器
# ============================================================

class PhasedSuccessEvaluator:
    """
    分阶段成功条件评估器（State-Grounded Phase Tracking）。

    特点：
    - current_phase 表示正在尝试的阶段；5 表示四阶段全部完成
    - 在线评估中阶段可回退，但 max_current_phase_reached 只前进
    - 每个仿真 step 中每个 condition 只采样一次
    - 低速稳定抓取只负责进入 Phase 3；Phase 3/4 由直接抓取状态维持
    """

    def __init__(self, stage_conditions: Dict[int, Condition],
                 grasp_held_condition: Condition):
        self.stage_conditions = stage_conditions
        self.grasp_held_condition = grasp_held_condition
        self.num_phases = 4
        self.current_phase = 1
        self.max_current_phase_reached = 1
        self._phase_completion_status = {i: False for i in range(1, self.num_phases + 1)}
        self._last_condition_status = {i: False for i in range(1, self.num_phases + 1)}
        self._last_grasp_held = False

    def reset(self):
        """重置评估器及各阶段条件状态。"""
        self.current_phase = 1
        self.max_current_phase_reached = 1
        self._phase_completion_status = {i: False for i in range(1, self.num_phases + 1)}
        self._last_condition_status = {i: False for i in range(1, self.num_phases + 1)}
        self._last_grasp_held = False
        for cond in self.stage_conditions.values():
            if hasattr(cond, 'reset'):
                cond.reset()
        self.grasp_held_condition.reset()

    def _sample_conditions_once(self) -> Dict[int, bool]:
        status = {}
        for phase_id in range(1, self.num_phases + 1):
            cond = self.stage_conditions.get(phase_id)
            status[phase_id] = bool(cond.condition_met()[0]) if cond is not None else False
        self._last_grasp_held = bool(self.grasp_held_condition.condition_met()[0])
        self._last_condition_status = status
        return status

    def _maintenance_met(self, phase: int, cond: Dict[int, bool]) -> bool:
        if phase == 1:
            return True
        if phase == 2:
            return cond[1]
        if phase in (3, 4):
            return self._last_grasp_held
        return True

    def _transition_met(self, phase: int, cond: Dict[int, bool]) -> bool:
        if phase == 1:
            return cond[1]
        if phase == 2:
            return cond[1] and cond[2]
        if phase == 3:
            return self._last_grasp_held and cond[3]
        if phase == 4:
            return self._last_grasp_held and cond[4]
        return False

    def evaluate_current_phase(self) -> Tuple[bool, int]:
        """按在线状态机推进当前阶段。"""
        old_phase = self.current_phase
        if self.current_phase >= 5:
            return False, self.num_phases

        cond = self._sample_conditions_once()

        if not self._maintenance_met(self.current_phase, cond):
            self.current_phase = 1

        while self.current_phase <= self.num_phases and self._transition_met(self.current_phase, cond):
            self.current_phase += 1

        self.max_current_phase_reached = max(
            self.max_current_phase_reached, self.current_phase
        )
        for phase_id in range(1, self.num_phases + 1):
            self._phase_completion_status[phase_id] = (
                self.max_current_phase_reached > phase_id
            )

        changed = self.current_phase != old_phase
        completed_phase = min(max(self.current_phase - 1, 0), self.num_phases)
        return changed, completed_phase

    def get_current_phase(self) -> int:
        """获取当前阶段 ID。"""
        return self.current_phase

    def is_phase_completed(self, phase_id: int) -> bool:
        """检查指定阶段是否已完成。"""
        return self._phase_completion_status.get(phase_id, False)

    def is_task_successful(self) -> bool:
        """检查四阶段任务是否整体完成。"""
        return self.current_phase >= 5

    def get_phase_progress(self) -> Dict:
        """获取阶段进度信息（供训练与在线评估记录）。"""
        return {
            'current_phase': self.current_phase,
            'current_phase_name': PHASE_NAMES.get(self.current_phase, "Unknown"),
            'max_current_phase_reached': self.max_current_phase_reached,
            'max_completed_phase': max(self.max_current_phase_reached - 1, 0),
            'total_phases': self.num_phases,
            'completed': self.is_task_successful(),
            'phase_status': self._phase_completion_status.copy(),
            'condition_status': self._last_condition_status.copy(),
            'grasp_held': self._last_grasp_held,
        }


# ============================================================
# 任务类
# ============================================================

class BimanualEdgeTablet(BimanualTask):
    """
    边缘悬空抓取任务：双臂协作将平板电脑从平台边缘推出并抓取 (Held-out)。

    策略类型: 1 (EdgeHang)

    路径点方案:
    - right_grasper: 右臂抓取（默认）
      - grasper路径点: waypoint0, 2, 4, 6
      - pusher路径点: waypoint1, 3, 5, 7
    - left_grasper: 左臂抓取（镜像）
      - grasper路径点: waypoint0_a, 2_a, 4_a, 6_a
      - pusher路径点: waypoint1_a, 3_a, 5_a, 7_a
    """

    STRATEGY_TYPE = 1  # EdgeHang策略

    def init_task(self) -> None:
        """初始化任务对象绑定、双方案路径点及最终成功条件。"""
        # 绑定平板物理体（视觉子对象为 Tablet_vis）
        self.target_object = Shape('Tablet_phy')
        self.box_edge = Dummy('box_edge')
        self.tablet_edge = Dummy('tablet_edge')

        self.register_graspable_objects([self.target_object])

        self.role_selector = ArmRoleSelector(
            robot=self.robot,
            right_tip_name="Panda_rightArm_tip",
            left_tip_name="Panda_leftArm_tip",
        )

        self.waypoint_sets = {
            'right_grasper': {
                'grasper': ['waypoint0', 'waypoint2', 'waypoint4', 'waypoint6'],
                'pusher': ['waypoint1', 'waypoint3', 'waypoint5', 'waypoint7']
            },
            'left_grasper': {
                'grasper': ['waypoint0_a', 'waypoint2_a', 'waypoint4_a', 'waypoint6_a'],
                'pusher': ['waypoint1_a', 'waypoint3_a', 'waypoint5_a', 'waypoint7_a']
            }
        }

        self.active_waypoint_mode = 'right_grasper'
        self.current_role_assignment = {'grasper': 'right', 'pusher': 'left'}
        self._setup_waypoint_mapping()
        self.phased_evaluator = None

        self.register_success_conditions([
            LiftedCondition(self.target_object, min_height=LIFT_MIN_HEIGHT),
            TightGraspCondition(self.robot, self.target_object),
        ])

    def _get_active_waypoints(self) -> Dict[str, List[str]]:
        """获取当前激活方案的路径点配置。"""
        return self.waypoint_sets[self.active_waypoint_mode]

    def _setup_waypoint_mapping(self):
        """根据当前激活方案和角色分配设置 scene.py 使用的 waypoint_mapping。"""
        active_wps = self._get_active_waypoints()
        self.waypoint_mapping = defaultdict(lambda: 'right')
        for role, arm in self.current_role_assignment.items():
            for wp in active_wps.get(role, []):
                self.waypoint_mapping[wp] = arm

    def _setup_phased_evaluator(self):
        """设置四阶段在线成功条件评估器。"""
        if self.box_edge is None or self.tablet_edge is None:
            logging.warning("BimanualEdgeTablet: box_edge or tablet_edge not found, phased evaluator disabled")
            self.phased_evaluator = None
            return

        pusher_arm = self.current_role_assignment['pusher']
        grasper_arm = self.current_role_assignment['grasper']

        pusher_gripper = (self.robot.left_gripper if pusher_arm == 'left'
                          else self.robot.right_gripper)
        grasper_gripper = (self.robot.right_gripper if grasper_arm == 'right'
                           else self.robot.left_gripper)
        pusher_tip_name = "Panda_leftArm_tip" if pusher_arm == 'left' else "Panda_rightArm_tip"

        try:
            pusher_tip = Dummy(pusher_tip_name)
        except Exception as e:
            logging.warning(f"Failed to get pusher tip dummy: {e}, phased evaluator disabled")
            self.phased_evaluator = None
            return

        active_wps = self._get_active_waypoints()
        lift_waypoints = []
        lift_wp_name = active_wps['grasper'][-1]
        if Object.exists(lift_wp_name):
            lift_waypoints.append(Dummy(lift_wp_name))

        stage_conditions = {
            1: EdgeOverhangCondition(
                self.target_object, self.box_edge, self.tablet_edge,
                min_overhang=EDGE_MIN_OVERHANG, velocity_threshold=0.2, required_stable_frames=3
            ),
            2: StableGraspCondition(
                grasper_gripper, self.target_object,
                velocity_threshold=0.03, required_stable_frames=8
            ),
            3: ClearPathCondition(
                pusher_gripper, self.target_object, pusher_tip,
                lift_waypoints=lift_waypoints, min_clearance=CLEAR_PATH_MIN_DISTANCE
            ),
            4: LiftedCondition(self.target_object, min_height=LIFT_MIN_HEIGHT),
        }
        grasp_held_condition = GraspedCondition(grasper_gripper, self.target_object)
        self.phased_evaluator = PhasedSuccessEvaluator(stage_conditions, grasp_held_condition)
        logging.info("BimanualEdgeTablet: PhasedSuccessEvaluator initialized successfully")

    def init_episode(self, index: int) -> List[str]:
        """
        初始化episode。

        注意：方案选择在 post_placement_setup() 中执行，
        因为需要在场景随机放置之后才能正确评估可行性和成本。
        """
        self._variation_index = index
        self._step_count = 0

        # 重置为默认方案（将在 post_placement_setup 中更新）
        self.active_waypoint_mode = 'right_grasper'
        self.current_role_assignment = {'grasper': 'right', 'pusher': 'left'}
        self._setup_waypoint_mapping()
        self._setup_phased_evaluator()
        if self.phased_evaluator:
            self.phased_evaluator.reset()

        return ['Pick up the tablet, creating sufficient space for a grasp if direct access is obstructed.']

    def post_placement_setup(self) -> None:
        """
        在场景随机放置后选择方案并设置评估器。

        此方法由 scene.py 在 _place_task() 之后、validate() 之前调用。
        此时场景已经被随机放置，可以正确评估可行性和成本。
        """
        # ===== [强制测试] 使用 right_grasper 方案 =====
        # 恢复自动选择：注释掉下面4行，取消注释自动选择部分
        self.active_waypoint_mode = 'left_grasper'
        self.current_role_assignment = {'grasper': 'left', 'pusher': 'right'}
        self._setup_waypoint_mapping()
        logging.info(f"[FORCE TEST] Using left_grasper scheme")

        # ===== [自动选择] 根据可行性和成本选择最优方案 =====
        # self.active_waypoint_mode, role_assignment = self.role_selector.select_scheme(
        #     self.waypoint_sets,
        #     critical_pusher_indices=[0]  # 检查第一个 pusher 路径点（Phase 1 起始点）
        # )
        # # 更新角色分配
        # if role_assignment != self.current_role_assignment:
        #     self.current_role_assignment = role_assignment
        #     self._setup_waypoint_mapping()
        #     logging.info(f"Scheme selected: {self.active_waypoint_mode}, "
        #                 f"roles: {self.current_role_assignment}")

        # ===== [临时] 仅收集 right_grasper 方案，否则跳过 =====
        # 恢复正常收集：注释掉下面3行
        from rlbench.backend.exceptions import DemoError
        if self.active_waypoint_mode != 'left_grasper':
            raise DemoError(f"Skipping: scheme={self.active_waypoint_mode}, want left_grasper", self)

        # ===== 设置分阶段评估器 =====
        self._setup_phased_evaluator()
        if self.phased_evaluator:
            self.phased_evaluator.reset()

    def variation_count(self) -> int:
        return 1

    @property
    def execution_phases(self):
        """动态生成四阶段执行计划，供 scene.py 的 execute_waypoints_bimanual_phased() 使用。"""
        active_wps = self._get_active_waypoints()
        pusher_arm = self.current_role_assignment['pusher']
        grasper_arm = self.current_role_assignment['grasper']
        pusher_wps = active_wps['pusher']
        grasper_wps = active_wps['grasper']
        return [
            # Phase 1: Pusher推动平板悬空 (3个路径点)
            {'arm': pusher_arm, 'waypoints': pusher_wps[:3], 'wait_after': 0.5},
            # Phase 2: Grasper接近并抓取 (3个路径点)
            {'arm': grasper_arm, 'waypoints': grasper_wps[:3], 'wait_after': 0.5},
            # Phase 3: Pusher撤离清道 (1个路径点)
            {'arm': pusher_arm, 'waypoints': [pusher_wps[3]], 'wait_after': 0.5},
            # Phase 4: Grasper抬起平板 (1个路径点)
            {'arm': grasper_arm, 'waypoints': [grasper_wps[3]], 'wait_after': 0.5},
        ]

    # ========== 策略和阶段标签接口（scene.py调用）==========

    def get_strategy_type(self) -> int:
        """返回策略类型"""
        return self.STRATEGY_TYPE

    def get_current_phase(self) -> int:
        """返回当前执行阶段"""
        if self.phased_evaluator is None:
            return 1
        return self.phased_evaluator.get_current_phase()

    def evaluate_phase_and_get_labels(self) -> Tuple[int, int]:
        """评估当前状态并返回策略类型和阶段类型标签，用于演示采集与在线记录。"""
        strategy_type = self.STRATEGY_TYPE
        if self.phased_evaluator is None:
            phase_type = 1
        else:
            self.phased_evaluator.evaluate_current_phase()
            phase_type = self.phased_evaluator.get_current_phase()
        return strategy_type, phase_type

    def get_phase_progress(self) -> Dict:
        """获取阶段进度信息"""
        if self.phased_evaluator is None:
            return {'current_phase': 1, 'current_phase_name': PHASE_NAMES[1],
                    'max_current_phase_reached': 1, 'max_completed_phase': 0,
                    'total_phases': 4, 'completed': False,
                    'phase_status': {1: False, 2: False, 3: False, 4: False},
                    'condition_status': {1: False, 2: False, 3: False, 4: False},
                    'grasp_held': False}
        return self.phased_evaluator.get_phase_progress()

    def get_role_assignment(self) -> Dict[str, str]:
        """返回当前的角色分配"""
        return self.current_role_assignment.copy()

    def get_active_scheme(self) -> str:
        """返回当前激活的路径点方案"""
        return self.active_waypoint_mode
