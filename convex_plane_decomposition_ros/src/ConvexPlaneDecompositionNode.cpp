#include "convex_plane_decomposition_ros/ConvexPlaneDecompositionRos.h"

#include "rclcpp/rclcpp.hpp"

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  rclcpp::Node::SharedPtr node = rclcpp::Node::make_shared(
      "convex_plane_decomposition_ros",
      rclcpp::NodeOptions()
          .allow_undeclared_parameters(true)
          .automatically_declare_parameters_from_overrides(true));

  // Processing frequency (parameter `frequency`) is limited inside, spin() returns only at shutdown
  convex_plane_decomposition::ConvexPlaneExtractionROS
      convex_plane_decomposition_ros(node);

  rclcpp::spin(node);
  rclcpp::shutdown();
  return 0;
}
