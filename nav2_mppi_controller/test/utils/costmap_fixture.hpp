// Copyright (c) 2026 kaidokert
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#ifndef UTILS__COSTMAP_FIXTURE_HPP_
#define UTILS__COSTMAP_FIXTURE_HPP_

#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "geometry_msgs/msg/point.hpp"

/**
 * @brief A recorded robot local costmap with the dump's pose, goal, plan and padded footprint.
 * Format: test/fixtures/README.md (recorded MPPI rejection costmaps).
 */
struct CostmapFixture
{
  unsigned int size_x{0};
  unsigned int size_y{0};
  double resolution{0.0};
  double origin_x{0.0};
  double origin_y{0.0};
  double pose_x{0.0}, pose_y{0.0}, pose_yaw{0.0};
  double goal_x{0.0}, goal_y{0.0}, goal_yaw{0.0};
  std::vector<geometry_msgs::msg::Point> footprint;
  std::vector<double> plan_x, plan_y, plan_yaw;
  std::vector<unsigned char> costs;
};

/**
 * @brief Load a costmap fixture; returns false and leaves `out` partial on a format error
 */
inline bool loadCostmapFixture(const std::string & path, CostmapFixture & out)
{
  std::ifstream file(path);
  if (!file) {
    return false;
  }
  std::stringstream body;
  std::string line;
  while (std::getline(file, line)) {
    if (!line.empty() && line[0] == '#') {
      continue;
    }
    body << line << '\n';
  }
  size_t n_fp = 0, n_plan = 0;
  if (!(body >> out.size_x >> out.size_y >> out.resolution >> out.origin_x >> out.origin_y >>
    out.pose_x >> out.pose_y >> out.pose_yaw >> out.goal_x >> out.goal_y >> out.goal_yaw >> n_fp))
  {
    return false;
  }
  out.footprint.resize(n_fp);
  for (auto & p : out.footprint) {
    if (!(body >> p.x >> p.y)) {
      return false;
    }
  }
  if (!(body >> n_plan)) {
    return false;
  }
  out.plan_x.resize(n_plan);
  out.plan_y.resize(n_plan);
  out.plan_yaw.resize(n_plan);
  for (size_t i = 0; i < n_plan; ++i) {
    if (!(body >> out.plan_x[i] >> out.plan_y[i] >> out.plan_yaw[i])) {
      return false;
    }
  }
  out.costs.clear();
  out.costs.reserve(static_cast<size_t>(out.size_x) * out.size_y);
  std::string row;
  for (unsigned int y = 0; y < out.size_y; ++y) {
    if (!(body >> row) || row.size() != 2u * out.size_x) {
      return false;
    }
    for (unsigned int x = 0; x < out.size_x; ++x) {
      out.costs.push_back(static_cast<unsigned char>(std::stoi(row.substr(2u * x, 2u), nullptr,
        16)));
    }
  }
  return true;
}

#endif  // UTILS__COSTMAP_FIXTURE_HPP_
