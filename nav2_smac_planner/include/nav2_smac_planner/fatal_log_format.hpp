// Copyright (c) 2026, Open Navigation LLC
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
// limitations under the License. Reserved.

#ifndef NAV2_SMAC_PLANNER__FATAL_LOG_FORMAT_HPP_
#define NAV2_SMAC_PLANNER__FATAL_LOG_FORMAT_HPP_

#include <cmath>
#include <cstdio>
#include <limits>
#include <string>

namespace nav2_smac_planner
{

// Text for the hard planning ceiling's fatal log lines only. Nothing here is read by the search.

/**
 * @brief A duration for a fatal log line
 * @param ms Duration in ms; not finite when nobody measured it
 * @return "12.3 ms", or "n/a" for a duration that was not measured
 * @note "n/a" means not measured and nothing else: a negative duration is a measured, wrong
 * value and is printed with its sign. A value too long for the buffer is cut, never overrun.
 */
inline std::string fatalLogMs(const double ms)
{
  if (!std::isfinite(ms)) {
    return "n/a";
  }
  char text[64];
  std::snprintf(text, sizeof(text), "%.1f ms", ms);
  return text;
}

/**
 * @brief The search's best heuristic distance for a fatal log line
 * @param distance Best heuristic distance; numeric max when the search scored no node
 * @return "1.234", or "n/a (no node scored)"
 */
inline std::string fatalLogHeuristicDistance(const float distance)
{
  if (!std::isfinite(distance) || distance >= std::numeric_limits<float>::max()) {
    return "n/a (no node scored)";
  }
  char text[64];
  std::snprintf(text, sizeof(text), "%.3f", static_cast<double>(distance));
  return text;
}

}  // namespace nav2_smac_planner

#endif  // NAV2_SMAC_PLANNER__FATAL_LOG_FORMAT_HPP_
