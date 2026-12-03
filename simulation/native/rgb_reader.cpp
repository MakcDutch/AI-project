// Native Harmonic transport boundary: original protobufs, latest-only buffers.
// No rendering, depth estimation, scaling, networking to aircraft or flight API.
#include <gz/transport/Node.hh>
#include <gz/msgs/image.pb.h>
#include <gz/msgs/camera_info.pb.h>
#include <arpa/inet.h>
#include <endian.h>
#include <unistd.h>
#include <signal.h>
#include <sys/prctl.h>
#include <array>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <iostream>
#include <mutex>
#include <string>

static volatile sig_atomic_t running = 1;
static void stop(int) { running = 0; }
static bool writeAll(const void *buf, size_t count) {
  auto p = static_cast<const char *>(buf);
  while (count) {
    const auto n = write(STDOUT_FILENO, p, count);
    if (n <= 0) return false;
    p += n; count -= n;
  }
  return true;
}
int main(int argc, char **argv) {
  if (argc != 5) { std::cerr << "Usage: rgb_reader RGB RGB_INFO DEPTH_INFO PARENT_PID\n"; return 2; }
  // Never leave a native subscriber orphaned after an owning Python process dies.
  const pid_t parent = static_cast<pid_t>(std::stol(argv[4]));
  if (prctl(PR_SET_PDEATHSIG, SIGTERM) != 0 || getppid() != parent) return 4;
  signal(SIGTERM, stop); signal(SIGINT, stop); signal(SIGPIPE, SIG_IGN);
  std::mutex mutex;
  std::condition_variable ready;
  std::array<std::string, 3> latest;
  std::array<bool, 3> dirty{false, false, false};
  std::array<uint64_t, 3> receipt{};
  uint64_t dropped = 0;
  gz::transport::Node node; // Destroy transport before the callback-owned buffers.
  auto store = [&](size_t type, const google::protobuf::Message &msg) {
    const auto now = std::chrono::duration_cast<std::chrono::nanoseconds>(
      std::chrono::steady_clock::now().time_since_epoch()).count();
    std::string bytes;
    msg.SerializeToString(&bytes);
    std::lock_guard<std::mutex> guard(mutex);
    if (type == 0 && dirty[0]) ++dropped;
    latest[type] = std::move(bytes); receipt[type] = now; dirty[type] = true; ready.notify_one();
  };
  if (!node.Subscribe<gz::msgs::Image>(argv[1], [&](const gz::msgs::Image &m) { store(0,m); }) ||
      !node.Subscribe<gz::msgs::CameraInfo>(argv[2], [&](const gz::msgs::CameraInfo &m) { store(1,m); }) ||
      !node.Subscribe<gz::msgs::CameraInfo>(argv[3], [&](const gz::msgs::CameraInfo &m) { store(2,m); })) {
    std::cerr << "Native Gazebo subscription rejected\n"; return 3;
  }
  while (running) {
    std::string bytes;
    uint8_t type = 0;
    uint64_t drop, received = 0;
    {
      std::unique_lock<std::mutex> lock(mutex);
      ready.wait_for(lock, std::chrono::milliseconds(100), [&] { return dirty[0] || dirty[1] || dirty[2]; });
      // Metadata first; each channel has one slot, never an accumulating queue.
      for (const size_t i : {1,2,0}) if (dirty[i]) {
        type = i+1; bytes = std::move(latest[i]); received = receipt[i]; dirty[i] = false; break;
      }
      drop = dropped;
    }
    if (!type) continue;
    const auto length = htonl(static_cast<uint32_t>(bytes.size()));
    const auto drops = htobe64(drop);
    const auto stamp = htobe64(received);
    if (!writeAll(&type,1) || !writeAll(&length,4) || !writeAll(&drops,8) || !writeAll(&stamp,8) ||
        !writeAll(bytes.data(), bytes.size())) break;
  }
  for (int i=1; i<4; ++i) node.Unsubscribe(argv[i]);
  return 0;
}
