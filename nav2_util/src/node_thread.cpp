// Copyright (c) 2019 Intel Corporation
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

#include <chrono>
#include <future>
#include <memory>
#include <thread>
#include "nav2_util/node_thread.hpp"
#include "nav2_util/control_timing.hpp"

namespace nav2_util
{

NodeThread::NodeThread(
  rclcpp::node_interfaces::NodeBaseInterface::SharedPtr node_base)
: node_(node_base)
{
  executor_ = std::make_shared<rclcpp::executors::SingleThreadedExecutor>();
  thread_ = std::make_unique<std::thread>(
    [&]()
    {
      nameTimingThread(node_->get_name());
      executor_->add_node(node_);
      executor_->spin();
      executor_->remove_node(node_);
    });
}

NodeThread::NodeThread(rclcpp::executors::SingleThreadedExecutor::SharedPtr executor)
: NodeThread(executor, "nav-executor")
{}

NodeThread::NodeThread(
  rclcpp::executors::SingleThreadedExecutor::SharedPtr executor, const std::string & name)
: executor_(executor)
{
  thread_ = std::make_unique<std::thread>(
    [this, name]() {
      nameTimingThread(name.c_str());
      executor_->spin();
    });
}

NodeThread::~NodeThread()
{
  // spin() sets its spinning flag when it starts, so a cancel() that lands before the thread
  // reaches spin() is lost and spin() would never return. Keep cancelling until the thread has
  // ended. The join runs on a helper thread so this class gains no member (no ABI change for
  // packages built against the old header). spin() still cannot return while a callback blocks;
  // warn once instead of waiting silently.
  if (std::this_thread::get_id() == thread_->get_id()) {
    thread_->join();  // Throws, as before: a thread cannot join itself.
  }
  auto joined = std::async(
    std::launch::async, [this]() {
      thread_->join();
    });
  executor_->cancel();
  const auto started = std::chrono::steady_clock::now();
  bool warned = false;
  while (joined.wait_for(std::chrono::milliseconds(1)) != std::future_status::ready) {
    executor_->cancel();
    if (!warned && std::chrono::steady_clock::now() - started > std::chrono::seconds(1)) {
      warned = true;
      RCLCPP_WARN(
        rclcpp::get_logger("nav2_util.node_thread"),
        "NodeThread teardown: the executor has not stopped spinning after 1 s; still waiting "
        "(a blocked callback?)");
    }
  }
  joined.get();
}

}  // namespace nav2_util
