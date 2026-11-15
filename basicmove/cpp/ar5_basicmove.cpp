// Independent commissioning examples. Does not load or execute training policies.
#include "motion.hpp"
#include "rokae/robot.h"
#include <any>
#include <atomic>
#include <chrono>
#include <csignal>
#include <functional>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <set>
#include <thread>

using Robot = rokae::BASICMOVE_ROBOT_CLASS;
using basicmove::require;
using basicmove::number;
using basicmove::Joints;
using Clock = std::chrono::steady_clock;
static_assert(std::atomic<bool>::is_always_lock_free, "Signal flag must be lock-free");
std::atomic<bool> interrupted{false};
void on_signal(int) { interrupted.store(true, std::memory_order_relaxed); }

void checked(const std::error_code& ec, const char* operation) {
  if (ec) throw std::runtime_error(std::string(operation) + ": " + ec.message());
}

template<class Range> void print_array(const char* label, const Range& values) {
  std::cout << label << " [";
  bool first = true;
  for (const auto value : values) {
    if (!first) std::cout << ", ";
    first = false;
    std::cout << value;
  }
  std::cout << "]\n";
}

void help() {
  std::cout <<
    "ar5_basicmove state --robot-ip IP\n"
    "ar5_basicmove movej --robot-ip IP --joint 1..7 --delta-rad D [--speed-ratio 0.02]\n"
    "ar5_basicmove stream --robot-ip IP --local-ip IP --joint 1..7 --delta-rad D [--duration-s 4]\n"
    "ar5_basicmove impedance <stream options> --stiffness K1,K2,K3,K4,K5,K6,K7\n"
    "Motion commands only print a plan unless --execute --expect-model EXACT_TYPE is added.\n"
    "Even a plan queries a real controller. Use trajectory_preview for fully offline work.\n"
    "Demo caps: |D| <= 0.02 rad, duration 2..30 s, NRT speed ratio <= 0.05.\n";
}

struct Args {
  std::string command, ip, local_ip, expected_model;
  unsigned joint = 0;
  double delta = 0, seconds = 4, speed = .02;
  Joints stiffness{};
  bool execute = false;
};

Args parse(int argc, char** argv) {
  Args a;
  a.command = argv[1];
  require(a.command == "state" || a.command == "movej" ||
          a.command == "stream" || a.command == "impedance", "Unknown command");
  std::set<std::string> allowed{"--robot-ip", "--expect-model"};
  if (a.command != "state") allowed.insert({"--joint", "--delta-rad"});
  if (a.command == "movej") allowed.insert("--speed-ratio");
  if (a.command == "stream" || a.command == "impedance")
    allowed.insert({"--local-ip", "--duration-s"});
  if (a.command == "impedance") allowed.insert("--stiffness");
  std::map<std::string, std::string> opts;
  for (int i = 2; i < argc; ++i) {
    const std::string name = argv[i];
    if (name == "--execute") {
      require(!a.execute, "Duplicate --execute");
      a.execute = true;
    } else {
      require(allowed.count(name) && i+1 < argc, "Unknown option or missing value: " + name);
      require(!opts.count(name), "Duplicate option: " + name);
      opts.emplace(name, argv[++i]);
    }
  }
  auto get = [&](const char* name) {
    require(opts.count(name), std::string("Missing ") + name);
    return opts.at(name);
  };
  a.ip = get("--robot-ip");
  require(!a.ip.empty(), "Robot IP is empty");
  if (opts.count("--expect-model")) a.expected_model = opts.at("--expect-model");
  if (a.command == "state") {
    require(!a.execute, "state does not accept --execute");
    return a;
  }
  const double j = number(get("--joint"));
  require(j >= 1 && j <= 7 && j == std::floor(j), "joint must be an integer in [1,7]");
  a.joint = static_cast<unsigned>(j);
  a.delta = number(get("--delta-rad"));
  require(std::abs(a.delta) > 0 && std::abs(a.delta) <= .02, "Invalid demo delta");
  if (opts.count("--duration-s")) a.seconds = number(opts.at("--duration-s"));
  require(a.seconds >= 2 && a.seconds <= 30, "Invalid duration");
  if (opts.count("--speed-ratio")) a.speed = number(opts.at("--speed-ratio"));
  require(a.speed > 0 && a.speed <= .05, "Invalid NRT speed ratio (0,0.05]");
  if (a.command == "stream" || a.command == "impedance") {
    a.local_ip = get("--local-ip");
    require(!a.local_ip.empty(), "Local IP is empty");
  }
  if (a.command == "impedance") {
    std::string values = get("--stiffness");
    for (unsigned i = 0; i < 7; ++i) {
      const auto comma = values.find(',');
      require((i == 6) == (comma == std::string::npos), "stiffness needs exactly seven values");
      a.stiffness[i] = number(values.substr(0, comma));
      require(a.stiffness[i] > 0, "stiffness must be positive; use manufacturer-approved values");
      if (comma != std::string::npos) values.erase(0, comma+1);
    }
  }
  require(!a.execute || !a.expected_model.empty(), "Execution needs --expect-model from state output");
  return a;
}

// All teardown steps are attempted, including when an earlier SDK call fails.
// No automatic alarm recovery, re-energizing, or resuming a previous command.
struct Session {
  Robot& robot;
  std::shared_ptr<rokae::RtMotionControlCobot<7>> rt;
  bool touched = false, nrt = false, rt_moving = false;
  explicit Session(Robot& r) : robot(r) {}
  bool close() noexcept {
    if (!touched) return true;
    bool ok = true;
    auto attempt = [&](const char* operation, auto call) {
      try { call(); }
      catch (const std::exception& e) {
        ok = false;
        std::cerr << "Cleanup " << operation << ": " << e.what() << '\n';
      } catch (...) { ok = false; }
    };
    if (rt_moving && rt) {
      attempt("stopLoop", [&]{ rt->stopLoop(); });
      attempt("stopMove", [&]{ rt->stopMove(); });
    }
    if (nrt) {
      attempt("stop", [&]{ std::error_code ec; robot.stop(ec); checked(ec, "stop"); });
      attempt("moveReset", [&]{ std::error_code ec; robot.moveReset(ec); checked(ec, "moveReset"); });
    }
    attempt("stopReceiveRobotState", [&]{ robot.stopReceiveRobotState(); });
    attempt("power off", [&]{ std::error_code ec; robot.setPowerState(false, ec); checked(ec, "power off"); });
    attempt("Idle", [&]{ std::error_code ec; robot.setMotionControlMode(rokae::MotionControlMode::Idle, ec); checked(ec, "Idle"); });
    touched = false;
    return ok;
  }
  ~Session() { close(); }
};

void wait_nrt(Robot& robot, const std::string& id) {
  using namespace rokae::EventInfoKey::MoveExecution;
  const auto deadline = Clock::now() + std::chrono::seconds(30);
  while (Clock::now() < deadline) {
    require(!interrupted, "Interrupted; stopping NRT command");
    std::error_code ec;
    const auto event = robot.queryEventInfo(rokae::Event::moveExecution, ec);
    checked(ec, "queryEventInfo");
    if (event.count(Error)) checked(std::any_cast<std::error_code>(event.at(Error)), "NRT execution");
    if (event.count(ID) && std::any_cast<std::string>(event.at(ID)) == id &&
        event.count(WaypointIndex) && std::any_cast<int>(event.at(WaypointIndex)) == 0 &&
        event.count(ReachTarget) && std::any_cast<bool>(event.at(ReachTarget))) return;
    const auto state = robot.operationState(ec); checked(ec, "operationState");
    require(state != rokae::OperationState::unknown, "Unknown controller state");
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }
  throw std::runtime_error("NRT command did not report target reached within 30 seconds");
}

int run(const Args& a) {
  Robot robot;
  Session session(robot);
  robot.connectToRobot(a.ip, a.local_ip);
  std::error_code ec;
  std::cout << std::setprecision(10);
  const auto info = robot.robotInfo(ec); checked(ec, "robotInfo");
  std::cout << "sdk=" << Robot::sdkVersion() << " controller=" << info.version
            << " model=" << info.type << " axes=" << info.joint_num << '\n';
  require(info.joint_num == 7 && info.type.find("AR5") != std::string::npos,
          "This example requires a controller reporting AR5 with seven axes");
  const auto state = robot.operationState(ec); checked(ec, "operationState");
  require(state == rokae::OperationState::idle, "Controller must be idle with no other control client");
  const auto q = robot.jointPos(ec); checked(ec, "jointPos");
  const auto dq = robot.jointVel(ec); checked(ec, "jointVel");
  const auto tau = robot.jointTorque(ec); checked(ec, "jointTorque");
  for (unsigned i = 0; i < 7; ++i)
    require(std::isfinite(q[i]) && std::isfinite(dq[i]) && std::isfinite(tau[i]), "Nonfinite controller state");
  print_array("q_rad", q); print_array("dq_rad_s", dq); print_array("measured_joint_torque_Nm", tau);
  const auto base = robot.baseFrame(ec); checked(ec, "baseFrame");
  print_array("base_frame_m_rad", base);
  const auto tool = robot.toolset(ec); checked(ec, "toolset");
  std::cout << "payload_mass_kg=" << tool.load.mass << '\n';
  print_array("payload_cog_m", tool.load.cog);
  print_array("payload_inertia_kg_m2", tool.load.inertia);
  std::array<double[2], 7> raw_limits{};
  const bool soft_enabled = robot.getSoftLimit(raw_limits, ec); checked(ec, "getSoftLimit");
  basicmove::Limits limits;
  for (unsigned i = 0; i < 7; ++i) limits[i] = {raw_limits[i][0], raw_limits[i][1]};
  std::cout << "soft_limits_enabled=" << soft_enabled << '\n';
  for (unsigned i = 0; i < 7; ++i) print_array(("joint"+std::to_string(i+1)+"_limits_rad").c_str(), limits[i]);
  if (a.command == "state") return 0;
  require(soft_enabled, "Enable and verify controller soft limits before a motion plan");
  auto plan = basicmove::make_plan(q, limits, a.joint, a.delta, a.seconds);
  print_array("planned_goal_rad", plan.goal);
  std::cout << "command=" << a.command;
  if (a.command == "movej") std::cout << " joint_speed_ratio=" << a.speed << " timing=controller_planned\n";
  else std::cout << " duration_s=" << plan.duration() << " update_period_s=0.001\n";
  if (!a.execute) { std::cout << "Plan only; no power or motion command sent.\n"; return 0; }
  require(info.type == a.expected_model, "Controller type does not exactly match --expect-model");
  const auto power = robot.powerState(ec); checked(ec, "powerState");
  require(power == rokae::PowerState::off, "Start execution from power-off; inspect the arm and payload first");
  require(!interrupted, "Interrupted before execution");
  session.touched = true;
  robot.setOperateMode(rokae::OperateMode::automatic, ec); checked(ec, "setOperateMode");
  const bool nrt = a.command == "movej";
  session.nrt = nrt;
  robot.setMotionControlMode(nrt ? rokae::MotionControlMode::NrtCommand : rokae::MotionControlMode::RtCommand, ec);
  checked(ec, "setMotionControlMode");
  if (nrt) { robot.moveReset(ec); checked(ec, "moveReset"); }
  robot.setPowerState(true, ec); checked(ec, "setPowerState");
  const auto fresh_q = robot.jointPos(ec); checked(ec, "jointPos after power-on");
  for (unsigned i = 0; i < 7; ++i)
    require(std::isfinite(fresh_q[i]) && std::abs(fresh_q[i]-q[i]) <= .003,
            "Arm moved since planning; stop and inspect before retrying");
  plan = basicmove::make_plan(fresh_q, limits, a.joint, a.delta, a.seconds);
  require(!interrupted, "Interrupted before motion");
  if (nrt) {
    rokae::JointPosition target(std::vector<double>(plan.goal.begin(), plan.goal.end()));
    rokae::MoveAbsJCommand cmd(target, 20, 0);
    cmd.jointSpeed = a.speed; // Ratio [0,1], independent of the speed argument in mm/s.
    std::string id;
    robot.moveAppend(cmd, id, ec); checked(ec, "moveAppend");
    robot.moveStart(ec); checked(ec, "moveStart");
    wait_nrt(robot, id);
  } else {
    session.rt = robot.getRtMotionController().lock();
    require(bool(session.rt), "No realtime controller");
    if (a.command == "impedance") {
      session.rt->setJointImpedance(a.stiffness, ec); checked(ec, "setJointImpedance");
    }
    robot.startReceiveRobotState(std::chrono::milliseconds(1),
      {rokae::RtSupportedFields::jointPos_m, rokae::RtSupportedFields::jointVel_m});
    struct LoopData {
      basicmove::Plan plan;
      rokae::JointPosition cmd;
      unsigned tick = 0;
      std::atomic<bool> state_fault{false};
      explicit LoopData(const basicmove::Plan& p)
        : plan(p), cmd(std::vector<double>(p.start.begin(), p.start.end())) {}
    };
    auto loop = std::make_shared<LoopData>(plan);
    std::function<rokae::JointPosition()> callback = [loop, &robot] {
      auto& cmd = loop->cmd;
      // SDK refreshes state before calling us. No RPC, IO, sleep or policy inference here.
      Joints measured{}, velocity{};
      bool bad = false;
      try {
        bad = robot.getStateData(rokae::RtSupportedFields::jointPos_m, measured) != 0;
        bad |= robot.getStateData(rokae::RtSupportedFields::jointVel_m, velocity) != 0;
      } catch (...) { bad = true; }
      for (unsigned i = 0; i < 7; ++i) {
        bad |= !std::isfinite(measured[i]) || !std::isfinite(velocity[i]) ||
               std::abs(measured[i]-cmd.joints[i]) > .05 || std::abs(velocity[i]) > .1;
      }
      if (bad || interrupted) {
        loop->state_fault.store(bad);
        cmd.setFinished(); // Stop from the last valid command; never substitute zeros.
        return cmd;
      }
      const auto sample = loop->plan.at(loop->tick);
      std::copy(sample.q.begin(), sample.q.end(), cmd.joints.begin());
      if (loop->tick++ >= loop->plan.steps) cmd.setFinished();
      return cmd;
    };
    try {
      session.rt->setControlLoop(callback, 0, true);
      session.rt_moving = true;
      session.rt->startMove(a.command == "impedance" ? rokae::RtControllerMode::jointImpedance
                                                    : rokae::RtControllerMode::jointPosition);
      session.rt->startLoop(true);
      session.rt->stopLoop();
      session.rt_moving = false; // setFinished also stops the move.
    } catch (...) {
      // Captured callback storage must outlive shutdown, including on SDK errors.
      session.close();
      throw;
    }
    require(!loop->state_fault.load(), "RT state invalid or demo tracking/velocity bounds exceeded");
    require(!interrupted, "Interrupted; RT command stopped");
  }
  const auto actual = robot.jointPos(ec); checked(ec, "final jointPos");
  print_array("final_q_rad", actual);
  require(session.close(), "Motion ended, but controller cleanup reported an error");
  std::cout << "Command completed; power-off and Idle requested successfully.\n";
  return 0;
}

int main(int argc, char** argv) {
  if (argc < 2 || std::string(argv[1]) == "--help") { help(); return 0; }
  std::signal(SIGINT, on_signal);
  std::signal(SIGTERM, on_signal);
  try { return run(parse(argc, argv)); }
  catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
