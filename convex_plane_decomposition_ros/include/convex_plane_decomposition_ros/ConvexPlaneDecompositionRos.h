#pragma once

#include <memory>
#include <string>
#include <vector>

#include <tf2_ros/buffer.h>
#include <tf2_ros/transform_listener.h>
#include <convex_plane_decomposition_msgs/msg/planar_terrain.hpp>
#include <geometry_msgs/msg/transform_stamped.hpp>
#include <visualization_msgs/msg/marker_array.hpp>
#include "rclcpp/rclcpp.hpp"

#include <Eigen/Geometry>

#include <grid_map_msgs/msg/grid_map.hpp>

#include <convex_plane_decomposition/Timer.h>

namespace convex_plane_decomposition {

// Forward declaration of the pipeline
class PlaneDecompositionPipeline;

class ConvexPlaneExtractionROS {
 public:
  ConvexPlaneExtractionROS(rclcpp::Node::SharedPtr node);

  ~ConvexPlaneExtractionROS();

 private:
  bool loadParameters();

  /**
   * Callback method for the incoming grid map message. The message is processed at once,
   * or by the processing timer when the processing frequency is limited.
   * @param message the incoming message.
   */
  void callback(const grid_map_msgs::msg::GridMap::ConstSharedPtr message);

  /** Processes the newest received map (if it was not processed yet) */
  void processLatestMap();

  /** Runs the plane decomposition and publishes the results */
  void processMap(const grid_map_msgs::msg::GridMap& message);

  /**
   * Looks up transform from sourceFrame to the target frame.
   * @return false if the transform is not available
   */
  bool getTransformToTargetFrame(const std::string& sourceFrame,
                                 const rclcpp::Time& time,
                                 Eigen::Isometry3d& transformation);

  // Parameters
  rclcpp::Node::SharedPtr node_;
  std::string elevationMapTopic_;
  std::string elevationLayer_;
  std::string targetFrameId_;
  double subMapWidth_;
  double subMapLength_;
  bool publishToController_;

  // Maximum processing frequency [Hz], not positive: every received map is processed
  double frequency_ = 0.0;

  // Layers of the grid map in the planar terrain message, empty: all layers
  std::vector<std::string> planarTerrainLayers_;

  // Newest map not processed yet (only with limited processing frequency)
  grid_map_msgs::msg::GridMap::ConstSharedPtr latestMap_;
  rclcpp::TimerBase::SharedPtr processingTimer_;

  // ROS communication
  rclcpp::Subscription<grid_map_msgs::msg::GridMap>::SharedPtr
      elevationMapSubscriber_;
  rclcpp::Publisher<grid_map_msgs::msg::GridMap>::SharedPtr
      filteredmapPublisher_;
  rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr
      boundaryPublisher_;
  rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr
      insetPublisher_;
  rclcpp::Publisher<convex_plane_decomposition_msgs::msg::PlanarTerrain>::
      SharedPtr regionPublisher_;
  tf2_ros::Buffer tfBuffer_;
  tf2_ros::TransformListener tfListener_;

  // Pipeline
  std::unique_ptr<PlaneDecompositionPipeline> planeDecompositionPipeline_;

  // Timing
  Timer callbackTimer_;
};

}  // namespace convex_plane_decomposition
