"""Simulated two-arm system: ros2 launch yam_moveit demo.launch.py [rviz:=true]"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from moveit_configs_utils import MoveItConfigsBuilder


def generate_launch_description():
    cfg = (MoveItConfigsBuilder("yam_dual", package_name="yam_moveit").robot_description(file_path="urdf/yam_dual.urdf")
           .robot_description_semantic(file_path="config/yam_dual.srdf").robot_description_kinematics(file_path="config/kinematics.yaml")
           .joint_limits(file_path="config/joint_limits.yaml").pilz_cartesian_limits(file_path="config/pilz_cartesian_limits.yaml")
           .trajectory_execution(file_path="config/moveit_controllers.yaml", moveit_manage_controllers=True)
           .planning_pipelines(pipelines=["ompl", "pilz_industrial_motion_planner"], default_planning_pipeline="ompl").to_moveit_configs())
    d = cfg.to_dict()
    for p in ("pilz_industrial_motion_planner", "ompl"):
        ad = d[p].get("response_adapters", [])
        t = "default_planning_response_adapters/AddTimeOptimalParameterization"
        if t not in ad:
            ad = [t] + ad
        d[p]["response_adapters"] = ad
        # follow the planned path closely (a straight line must stay straight) and in fine steps
        d[p]["totg"] = {"path_tolerance": 0.002 if p.startswith("pilz") else 0.02, "resample_dt": 0.05 if p.startswith("pilz") else 0.02, "min_angle_change": 0.001}
    share = cfg.package_path
    spawn = ["joint_state_broadcaster"] + [f"{s}_{p}_controller" for s in ("right", "left") for p in ("arm", "hand")]
    return LaunchDescription([
        DeclareLaunchArgument("rviz", default_value="false"),
        Node(package="robot_state_publisher", executable="robot_state_publisher", parameters=[cfg.robot_description], output="log"),
        Node(package="controller_manager", executable="ros2_control_node", parameters=[str(share / "config/ros2_controllers.yaml")],
             remappings=[("~/robot_description", "/robot_description")], output="log"),
        Node(package="controller_manager", executable="spawner", arguments=spawn, output="log"),
        Node(package="moveit_ros_move_group", executable="move_group", parameters=[d, {"publish_robot_description_semantic": True}], output="screen"),
        Node(package="yam_moveit", executable="move_to_pose.py", output="screen"),
        Node(package="rviz2", executable="rviz2", condition=IfCondition(LaunchConfiguration("rviz")), output="log",
             parameters=[cfg.robot_description, cfg.robot_description_semantic, cfg.robot_description_kinematics, cfg.planning_pipelines, cfg.joint_limits]),
    ])
