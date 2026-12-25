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
      spin_returned_.store(true);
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
      spin_returned_.store(true);
    });
}

NodeThread::~NodeThread()
{
  // spin() sets its spinning flag when it starts, so a cancel() that lands before the thread
  // reaches spin() is lost and spin() would never return. Cancel until spin() has returned.
  executor_->cancel();
  while (!spin_returned_.load()) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
    executor_->cancel();
  }
  thread_->join();
}

}  // namespace nav2_util
