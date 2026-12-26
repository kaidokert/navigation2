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

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include "nav2_util/node_thread.hpp"
#include "nav2_util/control_timing.hpp"

namespace nav2_util
{

namespace
{

// Set by a NodeThread's worker when it exits, waited on by the destructor.
struct ThreadExit
{
  std::mutex mutex;
  std::condition_variable cv;
  bool done{false};
};

// Signals ThreadExit however the worker leaves its function.
struct SignalExitOnScopeEnd
{
  std::shared_ptr<ThreadExit> exit;
  ~SignalExitOnScopeEnd()
  {
    {
      std::lock_guard<std::mutex> lock(exit->mutex);
      exit->done = true;
    }
    exit->cv.notify_all();
  }
};

// Each NodeThread's ThreadExit, kept here instead of as a member so that NodeThread's layout (and
// ABI) stays as upstream's: packages built against the stock header link this library too.
// Never destroyed, so NodeThreads torn down during static destruction still find it.
std::mutex & exitsMutex()
{
  static auto * mutex = new std::mutex;
  return *mutex;
}

std::unordered_map<const NodeThread *, std::shared_ptr<ThreadExit>> & exits()
{
  static auto * map = new std::unordered_map<const NodeThread *, std::shared_ptr<ThreadExit>>;
  return *map;
}

std::shared_ptr<ThreadExit> addExit(const NodeThread * owner)
{
  auto exit = std::make_shared<ThreadExit>();
  std::lock_guard<std::mutex> lock(exitsMutex());
  exits()[owner] = exit;
  return exit;
}

std::shared_ptr<ThreadExit> takeExit(const NodeThread * owner)
{
  std::lock_guard<std::mutex> lock(exitsMutex());
  auto it = exits().find(owner);
  if (it == exits().end()) {
    return nullptr;
  }
  auto exit = it->second;
  exits().erase(it);
  return exit;
}

// cancel() can throw if its guard condition cannot be triggered (e.g. during shutdown). It has
// already cleared the spinning flag by then; the destructor must not throw, so keep going.
void cancelNoThrow(const rclcpp::Executor::SharedPtr & executor)
{
  try {
    executor->cancel();
  } catch (...) {
  }
}

}  // namespace

NodeThread::NodeThread(
  rclcpp::node_interfaces::NodeBaseInterface::SharedPtr node_base)
: node_(node_base)
{
  executor_ = std::make_shared<rclcpp::executors::SingleThreadedExecutor>();
  auto exit = addExit(this);
  try {
    thread_ = std::make_unique<std::thread>(
      [this, exit]()
      {
        SignalExitOnScopeEnd signal{exit};
        nameTimingThread(node_->get_name());
        executor_->add_node(node_);
        executor_->spin();
        executor_->remove_node(node_);
      });
  } catch (...) {
    takeExit(this);
    throw;
  }
}

NodeThread::NodeThread(rclcpp::executors::SingleThreadedExecutor::SharedPtr executor)
: NodeThread(executor, "nav-executor")
{}

NodeThread::NodeThread(
  rclcpp::executors::SingleThreadedExecutor::SharedPtr executor, const std::string & name)
: executor_(executor)
{
  auto exit = addExit(this);
  try {
    thread_ = std::make_unique<std::thread>(
      [this, name, exit]() {
        SignalExitOnScopeEnd signal{exit};
        nameTimingThread(name.c_str());
        executor_->spin();
      });
  } catch (...) {
    takeExit(this);
    throw;
  }
}

NodeThread::~NodeThread()
{
  // spin() sets its spinning flag when it starts, so a cancel() that lands before the thread
  // reaches spin() is lost and spin() would never return. Keep cancelling, backing off from 1 ms
  // to 50 ms, until the thread has exited, then join. spin() cannot return while a callback
  // blocks; warn once instead of waiting silently.
  if (std::this_thread::get_id() == thread_->get_id()) {
    // A thread cannot join itself: join() throws and, in this destructor, terminates, as before.
    thread_->join();
  }
  auto exit = takeExit(this);
  cancelNoThrow(executor_);
  if (exit) {
    const auto started = std::chrono::steady_clock::now();
    auto poll = std::chrono::milliseconds(1);
    bool warned = false;
    std::unique_lock<std::mutex> lock(exit->mutex);
    while (!exit->cv.wait_for(lock, poll, [&exit]() {return exit->done;})) {
      lock.unlock();
      cancelNoThrow(executor_);
      poll = std::min(poll * 2, std::chrono::milliseconds(50));
      if (!warned && std::chrono::steady_clock::now() - started > std::chrono::seconds(1)) {
        warned = true;
        try {
          RCLCPP_WARN(
            rclcpp::get_logger("nav2_util.node_thread"),
            "NodeThread teardown: the executor has not stopped spinning after 1 s; still "
            "waiting (a blocked callback?)");
        } catch (...) {
        }
      }
      lock.lock();
    }
  }
  thread_->join();
}

}  // namespace nav2_util
