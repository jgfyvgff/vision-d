cmake_minimum_required(VERSION 3.16)

add_subdirectory(planner/tinympc)

# 核心瞄准与规划算法不拥有设备和推理 SDK，供离线工具直接复用。
add_library(auto_aim_core STATIC
    armor.cpp
    rm2027_edge_fitter.cpp
    solver.cpp
    aimer.cpp
    target.cpp
    tracker.cpp
    voter.cpp
    shooter.cpp
    planner/planner.cpp
    debug/debug_view.cpp
)
target_link_libraries(auto_aim_core PUBLIC tinympcstatic yaml-cpp fmt::fmt ${OpenCV_LIBS})

if(SRM_VISION_BUILD_HARDWARE)
    find_package(OpenVINO REQUIRED COMPONENTS Runtime)

    # 保留原 auto_aim 目标名称，真机入口继续链接检测与推理实现。
    add_library(auto_aim OBJECT
        classifier.cpp
        detector.cpp
        yolo.cpp
        yolos/rm2027_detector.cpp
        yolos/rm2027_pose.cpp
        yolos/yolov5.cpp
        yolos/yolov8.cpp
        yolos/yolo11.cpp
        multithread/commandgener.cpp
        multithread/mt_detector.cpp
    )

    target_link_libraries(auto_aim PUBLIC auto_aim_core io openvino::runtime)
endif()
