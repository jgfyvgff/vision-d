cmake_minimum_required(VERSION 3.16.3)

project(sp_vision)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_BUILD_TYPE Release)
message(STATUS "--------------------CMAKE_BUILD_TYPE: ${CMAKE_BUILD_TYPE}--------------------")

find_package(OpenCV REQUIRED)
find_package(fmt REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(spdlog REQUIRED)
find_package(yaml-cpp REQUIRED)
find_package(nlohmann_json REQUIRED)
option(SRM_VISION_BUILD_HARDWARE "Build inference and hardware executables" ON)
if(SRM_VISION_BUILD_HARDWARE)
    set(OpenVINO_DIR "/opt/intel/openvino_2024.6.0/runtime/cmake/" CACHE PATH "OpenVINO CMake package directory")
    find_package(OpenVINO REQUIRED)
endif()
option(SRM_VISION_ENABLE_ROS2 "Build ROS2 navigation publishing support" ON)
if(SRM_VISION_BUILD_HARDWARE AND SRM_VISION_ENABLE_ROS2)
    find_package(ament_cmake QUIET)
    find_package(rclcpp QUIET)
    find_package(std_msgs QUIET)
    find_package(rosidl_typesupport_cpp QUIET)
endif()

include_directories(${EIGEN3_INCLUDE_DIR})
include_directories(${OpenCV_INCLUDE_DIRS})
include_directories(${PROJECT_SOURCE_DIR})


add_subdirectory(tools)
add_subdirectory(tasks/auto_aim)
if(SRM_VISION_BUILD_HARDWARE)
    add_subdirectory(io)
    add_subdirectory(tasks/auto_buff)
    add_subdirectory(tasks/omniperception)
endif()

##################hardware-independent targets##################
include(CTest)
# 纯瞄准协调层不依赖相机和串口，离线测试与真机入口复用同一实现。
add_library(sentry_auto_aim_pipeline STATIC src/sentry_auto_aim/aim_pipeline.cpp)
target_link_libraries(sentry_auto_aim_pipeline PUBLIC auto_aim_core tools ${OpenCV_LIBS})

add_executable(auto_aim_model_test tests/auto_aim_model_test.cpp)
target_link_libraries(auto_aim_model_test ${OpenCV_LIBS} fmt::fmt yaml-cpp auto_aim_core tools)
add_test(NAME auto_aim_model_test COMMAND auto_aim_model_test)
set_tests_properties(auto_aim_model_test PROPERTIES WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")

add_executable(frame_sequence_gap_test tests/frame_sequence_gap_test.cpp)
add_test(NAME frame_sequence_gap_test COMMAND frame_sequence_gap_test)

add_executable(feedback_buffer_test tests/feedback_buffer_test.cpp)
target_link_libraries(feedback_buffer_test Eigen3::Eigen)
add_test(NAME feedback_buffer_test COMMAND feedback_buffer_test)

add_executable(gimbal_protocol_test tests/gimbal_protocol_test.cpp)
add_test(NAME gimbal_protocol_test COMMAND gimbal_protocol_test)

# 设备无关回归覆盖入口拆出的纯轨迹、诊断和空目标控制契约。
add_executable(sentry_aim_core_test
    tests/sentry_aim_core_test.cpp
    src/sentry_auto_aim/frame_telemetry.cpp
)
target_link_libraries(sentry_aim_core_test
    ${OpenCV_LIBS} fmt::fmt yaml-cpp sentry_auto_aim_pipeline tools async_debug_display nlohmann_json::nlohmann_json)
add_test(NAME sentry_aim_core_test
    COMMAND sentry_aim_core_test "${CMAKE_CURRENT_SOURCE_DIR}/configs/sentry_srm.yaml")
set_tests_properties(sentry_aim_core_test PROPERTIES
    WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")

add_executable(planner_test_offline tests/planner_test_offline.cpp)
target_link_libraries(planner_test_offline ${OpenCV_LIBS} fmt::fmt yaml-cpp auto_aim_core tools)

add_executable(planner_tx_gate_test tests/planner_tx_gate_test.cpp)
target_link_libraries(planner_tx_gate_test ${OpenCV_LIBS} fmt::fmt yaml-cpp auto_aim_core tools)
add_test(NAME planner_tx_gate_test COMMAND planner_tx_gate_test)
set_tests_properties(planner_tx_gate_test PROPERTIES WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")

add_executable(talos_sim_bridge_test tests/talos_sim_bridge_test.cpp)
target_link_libraries(talos_sim_bridge_test ${OpenCV_LIBS} fmt::fmt yaml-cpp sentry_auto_aim_pipeline tools)
add_test(NAME talos_sim_bridge_test
    COMMAND talos_sim_bridge_test "${CMAKE_CURRENT_SOURCE_DIR}/configs/sim_daedalus.yaml")
set_tests_properties(talos_sim_bridge_test PROPERTIES WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")

add_executable(rm2027_edge_fitter_test tests/rm2027_edge_fitter_test.cpp)
target_link_libraries(rm2027_edge_fitter_test ${OpenCV_LIBS} fmt::fmt yaml-cpp auto_aim_core tools)
add_test(NAME rm2027_edge_fitter_test
    COMMAND rm2027_edge_fitter_test "${CMAKE_CURRENT_SOURCE_DIR}/configs/sim_daedalus_rm2027.yaml")
set_tests_properties(rm2027_edge_fitter_test PROPERTIES WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")

add_executable(planner_tx_jsonl_replay tools/planner_tx_jsonl_replay.cpp)
target_link_libraries(planner_tx_jsonl_replay ${OpenCV_LIBS} fmt::fmt yaml-cpp auto_aim_core tools nlohmann_json::nlohmann_json)

add_executable(planner_reference_jsonl_replay tools/planner_reference_jsonl_replay.cpp)
target_link_libraries(planner_reference_jsonl_replay ${OpenCV_LIBS} fmt::fmt yaml-cpp auto_aim_core tools nlohmann_json::nlohmann_json)

if(SRM_VISION_BUILD_HARDWARE)

add_executable(detector_lightbar_test tests/detector_lightbar_test.cpp)
target_link_libraries(detector_lightbar_test ${OpenCV_LIBS} fmt::fmt yaml-cpp auto_aim auto_aim_core tools)
add_test(NAME detector_lightbar_test COMMAND detector_lightbar_test)
set_tests_properties(detector_lightbar_test PROPERTIES WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")

add_executable(rm2027_pose_e2e_test tests/rm2027_pose_e2e_test.cpp)
target_link_libraries(rm2027_pose_e2e_test ${OpenCV_LIBS} fmt::fmt yaml-cpp auto_aim auto_aim_core tools)

####################src###################
add_executable(standard src/standard.cpp)
add_executable(mt_standard src/mt_standard.cpp)
add_executable(standard_mpc src/standard_mpc.cpp)
add_executable(auto_aim_debug_mpc src/auto_aim_debug_mpc.cpp)
add_executable(mt_auto_aim_debug src/mt_auto_aim_debug.cpp)
add_executable(auto_buff_debug src/auto_buff_debug.cpp)
add_executable(auto_buff_debug_mpc src/auto_buff_debug_mpc.cpp)
add_executable(uav src/uav.cpp)
add_executable(uav_debug src/uav_debug.cpp)

target_link_libraries(standard ${OpenCV_LIBS} fmt::fmt yaml-cpp auto_aim auto_buff tools io)
target_link_libraries(mt_standard ${OpenCV_LIBS} fmt::fmt yaml-cpp auto_aim auto_buff tools io)
target_link_libraries(standard_mpc ${OpenCV_LIBS} fmt::fmt yaml-cpp auto_aim auto_buff tools io)
target_link_libraries(auto_aim_debug_mpc ${OpenCV_LIBS} fmt::fmt yaml-cpp auto_aim auto_buff tools io)
target_link_libraries(mt_auto_aim_debug ${OpenCV_LIBS} fmt::fmt yaml-cpp auto_aim auto_buff tools io)
target_link_libraries(auto_buff_debug ${OpenCV_LIBS} fmt::fmt yaml-cpp auto_buff tools io ${CERES_LIBRARIES})
target_link_libraries(auto_buff_debug_mpc ${OpenCV_LIBS} fmt::fmt yaml-cpp auto_buff tools io ${CERES_LIBRARIES})
target_link_libraries(uav ${OpenCV_LIBS} fmt::fmt yaml-cpp auto_aim auto_buff tools io)
target_link_libraries(uav_debug ${OpenCV_LIBS} fmt::fmt yaml-cpp auto_aim tools io)

##################calibration################
add_subdirectory(calibration)
add_executable(capture calibration/capture.cpp)
add_executable(calibrate_camera calibration/calibrate_camera.cpp)
add_executable(calibrate_handeye calibration/calibrate_handeye.cpp)
add_executable(calibrate_robotworld_handeye calibration/calibrate_robotworld_handeye.cpp)
add_executable(split_video calibration/split_video.cpp)
add_executable(capture_uvc_handeye calibration/capture_uvc_handeye.cpp)
add_executable(calibrate_uvc_handeye calibration/calibrate_uvc_handeye.cpp)

target_link_libraries(capture ${OpenCV_LIBS} fmt::fmt tools io)
target_link_libraries(calibrate_camera ${OpenCV_LIBS} fmt::fmt yaml-cpp tools)
target_link_libraries(calibrate_handeye ${OpenCV_LIBS} fmt::fmt yaml-cpp tools)
target_link_libraries(calibrate_robotworld_handeye ${OpenCV_LIBS} fmt::fmt yaml-cpp tools)
target_link_libraries(split_video ${OpenCV_LIBS} fmt::fmt tools)
target_link_libraries(capture_uvc_handeye ${OpenCV_LIBS} fmt::fmt yaml-cpp uvc_calibration tools io)
target_link_libraries(calibrate_uvc_handeye ${OpenCV_LIBS} fmt::fmt yaml-cpp uvc_calibration tools)

##################tests##################
add_executable(auto_aim_test tests/auto_aim_test.cpp)
add_executable(auto_buff_test tests/auto_buff_test.cpp)
add_executable(camera_detect_test tests/camera_detect_test.cpp)
add_executable(camera_config_test tests/camera_config_test.cpp)
add_executable(camera_test tests/camera_test.cpp)
add_executable(camera_thread_test tests/camera_thread_test.cpp)
add_executable(cboard_test tests/cboard_test.cpp)
add_executable(fire_test tests/fire_test.cpp)
add_executable(detector_video_test tests/detector_video_test.cpp)
add_executable(gimbal_response_test tests/gimbal_response_test.cpp)
add_executable(multi_usbcamera_test tests/multi_usbcamera_test.cpp)
add_executable(usbcamera_detect_test tests/usbcamera_detect_test.cpp)
add_executable(usbcamera_test tests/usbcamera_test.cpp)
add_executable(handeye_test tests/handeye_test.cpp)
add_executable(dm_test tests/dm_test.cpp)
add_executable(minimum_vision_system tests/minimum_vision_system.cpp)

target_link_libraries(auto_aim_test ${OpenCV_LIBS} fmt::fmt yaml-cpp tools io auto_aim)
target_link_libraries(auto_buff_test ${OpenCV_LIBS} fmt::fmt yaml-cpp auto_buff tools io)
target_link_libraries(camera_detect_test ${OpenCV_LIBS} fmt::fmt yaml-cpp tools auto_aim io)
target_link_libraries(camera_config_test fmt::fmt yaml-cpp tools io ${OpenCV_LIBS})
target_link_libraries(camera_test ${OpenCV_LIBS} fmt::fmt tools io)
target_link_libraries(camera_thread_test ${OpenCV_LIBS} fmt::fmt auto_aim tools io)
target_link_libraries(cboard_test ${OpenCV_LIBS} fmt::fmt tools io)
target_link_libraries(fire_test ${OpenCV_LIBS} fmt::fmt tools io)
target_link_libraries(detector_video_test ${OpenCV_LIBS} fmt::fmt yaml-cpp tools auto_aim)
target_link_libraries(gimbal_response_test ${OpenCV_LIBS} fmt::fmt yaml-cpp tools io)
target_link_libraries(multi_usbcamera_test ${OpenCV_LIBS} fmt::fmt tools io)
target_link_libraries(usbcamera_detect_test ${OpenCV_LIBS} fmt::fmt yaml-cpp tools io auto_aim)
target_link_libraries(usbcamera_test ${OpenCV_LIBS} fmt::fmt yaml-cpp tools io)
target_link_libraries(handeye_test ${OpenCV_LIBS} fmt::fmt yaml-cpp tools io auto_aim)
target_link_libraries(dm_test ${OpenCV_LIBS} fmt::fmt yaml-cpp tools io)
target_link_libraries(minimum_vision_system ${OpenCV_LIBS} fmt::fmt yaml-cpp tools io auto_aim)

add_executable(gimbal_test tests/gimbal_test.cpp)
target_link_libraries(gimbal_test ${OpenCV_LIBS} fmt::fmt yaml-cpp auto_aim tools io)

add_executable(gimbal_polarity_test tests/gimbal_polarity_test.cpp)
target_link_libraries(gimbal_polarity_test ${OpenCV_LIBS} fmt::fmt yaml-cpp tools io)

add_executable(planner_test tests/planner_test.cpp)
target_link_libraries(planner_test ${OpenCV_LIBS} fmt::fmt yaml-cpp auto_aim tools io)

add_executable(sentry_multithread src/sentry_multithread.cpp)
target_link_libraries(sentry_multithread fmt::fmt yaml-cpp auto_aim omniperception tools io async_debug_display ${OpenCV_LIBS})

# 独立自瞄入口，不依赖全向感知模块。
add_executable(sentry_auto_aim_test
    src/sentry_auto_aim_test.cpp
    src/sentry_auto_aim/frame_capture_worker.cpp
    src/sentry_auto_aim/options.cpp
    src/sentry_auto_aim/run_summary.cpp
    src/sentry_auto_aim/frame_telemetry.cpp
)
target_link_libraries(sentry_auto_aim_test fmt::fmt yaml-cpp auto_aim sentry_auto_aim_pipeline tools io async_video_recorder async_debug_display ${OpenCV_LIBS})

# Daedalus Talos 共享内存闭环自瞄仿真入口（复用 YOLO 与 AimPipeline，不依赖实体相机和串口）。
add_executable(sentry_sim_auto_aim src/sentry_sim_auto_aim.cpp)
target_link_libraries(sentry_sim_auto_aim
    fmt::fmt yaml-cpp auto_aim sentry_auto_aim_pipeline tools async_video_recorder async_debug_display nlohmann_json::nlohmann_json ${OpenCV_LIBS})

# 使用已录制视频离线测量 YOLO 检测吞吐，不启动 Tracker 或设备通信。
add_executable(yolo_video_benchmark tools/yolo_video_benchmark.cpp)
target_link_libraries(yolo_video_benchmark
    fmt::fmt yaml-cpp auto_aim tools ${OpenCV_LIBS} nlohmann_json::nlohmann_json)

# 只有在找到 ROS 环境时才会添加 ROS 相关的 sentry 和 publish_test
if(SRM_VISION_ENABLE_ROS2 AND ament_cmake_FOUND AND rclcpp_FOUND AND std_msgs_FOUND AND rosidl_typesupport_cpp_FOUND)
    # 编译 sentry 和 publish_test
    add_executable(sentry src/sentry.cpp)
    add_executable(sentry_bp src/sentry_bp.cpp)
    add_executable(sentry_debug src/sentry_debug.cpp)
    add_executable(publish_test tests/publish_test.cpp)

    target_link_libraries(sentry ${OpenCV_LIBS} fmt::fmt yaml-cpp auto_aim omniperception tools io)
    target_link_libraries(sentry_bp ${OpenCV_LIBS} fmt::fmt yaml-cpp auto_aim omniperception tools io)
    target_link_libraries(sentry_debug ${OpenCV_LIBS} fmt::fmt yaml-cpp auto_aim omniperception tools io)
    target_compile_definitions(sentry_multithread PRIVATE SRM_VISION_WITH_ROS2)
    target_link_libraries(publish_test ${OpenCV_LIBS} fmt::fmt tools io auto_aim)
else()
    message(STATUS "ROS2 environment not found, skipping ROS2-related code.")
endif()
endif()  # SRM_VISION_BUILD_HARDWARE
