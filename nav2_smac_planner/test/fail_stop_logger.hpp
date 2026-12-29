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

#ifndef FAIL_STOP_LOGGER_HPP_
#define FAIL_STOP_LOGGER_HPP_

#include <chrono>
#include <cstdarg>
#include <cstdio>
#include <string>
#include <thread>

#include "rcutils/logging.h"

// Death-test helpers for the search's hard planning ceiling (a_star.cpp). The fail-stop
// line reaches /rosout only when it goes through a logger rcl publishes for: the planner
// node's own logger (or a child registered from it). These helpers show which logger
// the line went through, on stderr, where a death test can match it.
namespace fail_stop_logger
{

inline rcutils_logging_output_handler_t & forwardedHandler()
{
  static rcutils_logging_output_handler_t handler = nullptr;
  return handler;
}

// Prints the logger name and unformatted text of each FATAL line, then hands every line
// to the handler rclcpp installed (console and /rosout) unchanged.
inline void recordFatal(
  const rcutils_log_location_t * location, int severity, const char * name,
  rcutils_time_point_value_t timestamp, const char * format, va_list * args)
{
  if (severity == RCUTILS_LOG_SEVERITY_FATAL) {
    std::fprintf(stderr, "fatal logger [%s] format [%s]\n", name, format);
    std::fflush(stderr);
  }
  if (forwardedHandler() != nullptr) {
    forwardedHandler()(location, severity, name, timestamp, format, args);
  }
}

// Call after rclcpp::init, inside the death test's statement
inline void recordFatalLoggers()
{
  forwardedHandler() = rcutils_logging_get_output_handler();
  rcutils_logging_set_output_handler(recordFatal);
}

// Pattern for testing::ContainsRegex: the in-search fail-stop line, logged through `logger`
// (a logger name made of letters, digits, '_' and '.')
inline std::string inSearchLineUnder(const std::string & logger)
{
  return "fatal logger \\[" + logger + "] format \\[CRITICAL TIMING FAILURE: "
         "SmacPlannerHybrid exceeded hard planning time ceiling of .*"
         "Path found: no \\(search still running\\)\\. Hard terminating planner\\.]";
}

// Cancel check that outlasts a 200 ms ceiling. The search runs it before its first
// deadline check, so the in-search line fires before any node is expanded.
inline bool slowCancelCheck()
{
  std::this_thread::sleep_for(std::chrono::milliseconds(250));
  return false;
}

}  // namespace fail_stop_logger

#endif  // FAIL_STOP_LOGGER_HPP_
