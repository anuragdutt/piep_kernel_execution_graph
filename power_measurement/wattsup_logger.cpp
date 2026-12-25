// Log whole-server power from the Watts Up Pro meters to a CSV file, with as little load on the server as possible.
//
// guppy has two power supplies with a meter on each cable. Server power is the sum of both; one meter alone shows about
// half of it at high load. The program therefore uses every /dev/ttyUSB* port and refuses to start unless it finds two.
//
//   Build:                    g++ -O2 -std=c++17 -o power_measurement/wattsup_logger power_measurement/wattsup_logger.cpp
//   Log for 60 seconds:       power_measurement/wattsup_logger --duration 60 --label idle
//   Log until Ctrl-C or kill: power_measurement/wattsup_logger
//
// Every run writes a new file, data/wattsup_<date>_<time>[_<label>].csv, with one row per reading (one a second):
//   time, unix_time_s   when the reading arrived
//   elapsed_s           seconds since the first row, from a clock that is never adjusted
//   wall_power_w        whole-server power: the sum of all meters
//   wall_energy_wh      sum of the meters' own running energy counters (0.1 Wh steps, not reset by this program)
//   meter_reading       number of the reading. If a meter is silent for 3 s, a row with empty fields marks the gap.
//   meter<i>_power_w    each meter on its own, in the order of the ports
// A row is written once every meter has sent a new reading, so the values in it are at most about a second apart.
//
// Why it costs so little: the kernel collects the characters and wakes this program only when a whole record has arrived
// (canonical terminal input with ';' as the end-of-line character). It then does one read and one write and sleeps again.
// It reads no GPU or CPU counters; power_logger.py does. Only one program can read a meter at a time.

#include <fcntl.h>
#include <getopt.h>
#include <poll.h>
#include <sys/file.h>
#include <sys/resource.h>
#include <termios.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr double kSilentSeconds = 3.0;   // the meter normally reports every second
constexpr double kStartSeconds = 4.0;    // how long to wait for the first reading
constexpr int kMeters = 2;               // guppy: one for each power supply
constexpr char kStartLogging[] = "#L,W,3,E,,1;";  // tells the meter to send one record a second

volatile sig_atomic_t stop_requested = 0;

struct Reading {
    double unix_s, mono_s;
    long deciwatts, deciwatt_hours;  // -1: field disabled in the meter
};

std::runtime_error system_error(const std::string& what) {
    return std::runtime_error(what + ": " + std::strerror(errno));
}

double seconds(clockid_t clock) {
    timespec t;
    clock_gettime(clock, &t);
    return t.tv_sec + t.tv_nsec / 1e9;
}

// A record is "#d,-,18,W*10,V*10,A*1000,Wh*10,...;", with '_' for a disabled field.
bool parse(const char* text, size_t length, Reading& reading) {
    const char* end = text + length;
    if (length == 0 || end[-1] != ';') return false;
    const char* p = static_cast<const char*>(memrchr(text, '#', length));
    if (!p || end - p < 3 || std::memcmp(p, "#d,", 3) != 0) return false;
    long fields[6] = {-1, -1, -1, -1, -1, -1};
    p += 3;
    for (long& field : fields) {
        const char* start = p;
        long value = 0;
        while (p < end && *p >= '0' && *p <= '9' && p - start < 9) value = value * 10 + (*p++ - '0');
        if (p > start && (*p == ',' || *p == ';')) field = value;
        while (p < end && *p != ',') ++p;
        if (p == end) break;
        ++p;
    }
    reading.deciwatts = fields[2];
    reading.deciwatt_hours = fields[5];
    return reading.deciwatts >= 0;
}

class Meter {
public:
    explicit Meter(const std::string& port) : port_(port) {
        fd_ = open(port.c_str(), O_RDWR | O_NOCTTY | O_NONBLOCK | O_CLOEXEC);
        if (fd_ < 0) throw system_error("cannot open " + port);
        if (flock(fd_, LOCK_EX | LOCK_NB) != 0) throw std::runtime_error(port + " is in use by another logger");
        termios tty{};
        if (tcgetattr(fd_, &tty) != 0) throw system_error(port + " is not a serial port");
        tty.c_iflag = INLCR | IGNCR;  // the line feed after each record must not count as an end of line
        tty.c_oflag = 0;
        tty.c_cflag = CS8 | CREAD | CLOCAL;
        tty.c_lflag = ICANON;  // no echo: nothing may be sent back to the meter
        std::fill(std::begin(tty.c_cc), std::end(tty.c_cc), _POSIX_VDISABLE);
        tty.c_cc[VEOL] = ';';
        cfsetispeed(&tty, B115200);
        cfsetospeed(&tty, B115200);
        if (tcsetattr(fd_, TCSANOW, &tty) != 0) throw system_error("cannot set up " + port);
        tcflush(fd_, TCIFLUSH);
    }
    ~Meter() { close(fd_); }

    void start_logging() {
        if (write(fd_, kStartLogging, sizeof kStartLogging - 1) < 0) throw system_error("cannot write to " + port_);
    }

    // Take the record that has arrived. False if it holds no reading.
    bool take(Reading& reading) {
        char record[4096];
        ssize_t length = read(fd_, record, sizeof record);
        if (length < 0 && (errno == EAGAIN || errno == EINTR)) return false;
        if (length <= 0) throw std::runtime_error("lost the meter on " + port_ + " (unplugged?)");
        return parse(record, length, reading);
    }

    int fd() const { return fd_; }
    const std::string& port() const { return port_; }

private:
    std::string port_;
    int fd_ = -1;
};

// All meters of the server, read together.
class Meters {
public:
    explicit Meters(const std::vector<std::string>& ports) : latest_(ports.size()), fresh_(ports.size(), false) {
        for (const std::string& port : ports) meters_.push_back(std::make_unique<Meter>(port));
    }

    // Sleep until every meter has sent a new reading. False at the deadline (monotonic seconds) or when asked to stop.
    bool next(double deadline, const sigset_t& signals_while_asleep, std::vector<Reading>& readings) {
        std::vector<pollfd> requests;
        for (const auto& meter : meters_) requests.push_back({meter->fd(), POLLIN, 0});
        while (!stop_requested) {
            double left = deadline - seconds(CLOCK_MONOTONIC);
            if (left <= 0) return false;
            left = std::min(left, 1e6);
            timespec timeout{static_cast<time_t>(left), static_cast<long>((left - std::floor(left)) * 1e9)};
            int ready = ppoll(requests.data(), requests.size(), &timeout, &signals_while_asleep);
            if (ready < 0 && errno != EINTR) throw system_error("waiting for the meters");
            if (ready <= 0) continue;
            for (size_t i = 0; i < meters_.size(); ++i) {
                if (!requests[i].revents) continue;
                Reading reading{seconds(CLOCK_REALTIME), seconds(CLOCK_MONOTONIC), -1, -1};
                if (!meters_[i]->take(reading)) continue;
                latest_[i] = reading;
                fresh_[i] = true;
            }
            if (std::find(fresh_.begin(), fresh_.end(), false) == fresh_.end()) {
                std::fill(fresh_.begin(), fresh_.end(), false);
                readings = latest_;
                return true;
            }
        }
        return false;
    }

    // The meters that have not sent anything since the last complete set of readings.
    std::vector<Meter*> silent() const {
        std::vector<Meter*> out;
        for (size_t i = 0; i < meters_.size(); ++i)
            if (!fresh_[i]) out.push_back(meters_[i].get());
        return out;
    }

private:
    std::vector<std::unique_ptr<Meter>> meters_;
    std::vector<Reading> latest_;
    std::vector<bool> fresh_;
};

// Whole-server reading: the time of the newest one and the sum over the meters.
Reading total(const std::vector<Reading>& readings) {
    Reading sum{0, 0, 0, 0};
    for (const Reading& r : readings) {
        sum.unix_s = std::max(sum.unix_s, r.unix_s);
        sum.mono_s = std::max(sum.mono_s, r.mono_s);
        sum.deciwatts += r.deciwatts;
        sum.deciwatt_hours = sum.deciwatt_hours < 0 || r.deciwatt_hours < 0 ? -1 : sum.deciwatt_hours + r.deciwatt_hours;
    }
    return sum;
}

class CsvFile {
public:
    CsvFile(const std::filesystem::path& directory, const std::string& label, double unix_s, size_t meters)
        : meters_(meters) {
        std::filesystem::create_directories(directory);
        char stamp[32];
        time_t t = static_cast<time_t>(unix_s);
        strftime(stamp, sizeof stamp, "%Y-%m-%d_%H-%M-%S", localtime(&t));
        path = directory / ("wattsup_" + std::string(stamp) + (label.empty() ? "" : "_" + label) + ".csv");
        fd_ = open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_APPEND | O_CLOEXEC, 0644);  // never overwrite a run
        if (fd_ < 0) throw system_error("cannot create " + path.string());
        std::string header = "time,unix_time_s,elapsed_s,wall_power_w,wall_energy_wh,meter_reading";
        for (size_t i = 1; i <= meters_; ++i) header += ",meter" + std::to_string(i) + "_power_w";
        put((header + "\n").c_str());
    }
    ~CsvFile() { close(fd_); }

    // number 0 marks a gap: the time columns only
    void row(const Reading& r, const std::vector<Reading>& each, double start_mono_s, long number) {
        char line[512], date[24], zone[8], energy[24] = "";
        double unix_s = std::round(r.unix_s * 1000) / 1000;
        time_t whole = static_cast<time_t>(unix_s);
        tm local;
        localtime_r(&whole, &local);
        strftime(date, sizeof date, "%Y-%m-%dT%H:%M:%S", &local);
        strftime(zone, sizeof zone, "%z", &local);
        int n = snprintf(line, sizeof line, "%s.%03d%.3s:%s,%.3f,%.3f,", date,
                         static_cast<int>(std::lround((unix_s - whole) * 1000)), zone, zone + 3, unix_s,
                         r.mono_s - start_mono_s);
        if (number == 0) {
            n += snprintf(line + n, sizeof line - n, ",,");
        } else {
            if (r.deciwatt_hours >= 0) snprintf(energy, sizeof energy, "%.1f", r.deciwatt_hours / 10.0);
            n += snprintf(line + n, sizeof line - n, "%.1f,%s,%ld", r.deciwatts / 10.0, energy, number);
        }
        for (size_t i = 0; i < meters_; ++i)
            n += number == 0 ? snprintf(line + n, sizeof line - n, ",")
                             : snprintf(line + n, sizeof line - n, ",%.1f", each[i].deciwatts / 10.0);
        snprintf(line + n, sizeof line - n, "\n");
        put(line);
    }

    std::filesystem::path path;

private:
    void put(const char* text) {
        ssize_t length = static_cast<ssize_t>(std::strlen(text));
        if (write(fd_, text, length) != length) throw system_error("cannot write " + path.string());
    }
    size_t meters_;
    int fd_ = -1;
};

std::string join(const std::vector<Meter*>& meters) {
    std::string out;
    for (const Meter* meter : meters) out += (out.empty() ? "" : " and ") + meter->port();
    return out;
}

int run(const std::vector<std::string>& ports, const std::filesystem::path& directory, const std::string& label, double duration) {
    // Signals are delivered only while asleep in ppoll, so a stop request cannot be missed.
    sigset_t blocked, while_asleep;
    sigemptyset(&blocked);
    sigaddset(&blocked, SIGINT);
    sigaddset(&blocked, SIGTERM);
    sigprocmask(SIG_BLOCK, &blocked, &while_asleep);
    sigdelset(&while_asleep, SIGINT);
    sigdelset(&while_asleep, SIGTERM);
    struct sigaction action {};
    action.sa_handler = [](int) { stop_requested = 1; };
    sigaction(SIGINT, &action, nullptr);
    sigaction(SIGTERM, &action, nullptr);

    Meters meters(ports);
    std::vector<Reading> each;
    if (!meters.next(seconds(CLOCK_MONOTONIC) + kStartSeconds, while_asleep, each)) {
        if (stop_requested) return 130;
        for (Meter* meter : meters.silent()) meter->start_logging();  // the meters normally stream already
        if (!meters.next(seconds(CLOCK_MONOTONIC) + kStartSeconds, while_asleep, each)) {
            if (stop_requested) return 130;
            throw std::runtime_error("no reading from the Watts Up on " + join(meters.silent()));
        }
    }
    Reading r = total(each);

    CsvFile csv(directory, label, r.unix_s, ports.size());
    printf("logging %zu meter%s to %s\n", ports.size(), ports.size() == 1 ? "" : "s", csv.path.c_str());
    fflush(stdout);

    const double start = r.mono_s, end = start + duration;
    double last_row = start, sum = 0;
    long count = 0, gaps = 0, lowest = std::numeric_limits<long>::max(), highest = 0;
    auto report = [&] {
        rusage used;
        getrusage(RUSAGE_SELF, &used);
        double cpu_ms = (used.ru_utime.tv_sec + used.ru_stime.tv_sec) * 1e3 +
                        (used.ru_utime.tv_usec + used.ru_stime.tv_usec) / 1e3;
        printf("%ld readings in %.1f s: mean %.1f W, min %.1f W, max %.1f W\n", count, last_row - start,
               sum / count / 10, lowest / 10.0, highest / 10.0);
        if (gaps) printf("WARNING: a meter was silent; %ld empty rows mark the gaps\n", gaps);
        printf("this logger used %.1f ms of CPU time and woke up %ld times\nsaved %s\n", cpu_ms, used.ru_nvcsw,
               csv.path.c_str());
    };
    try {
        bool have_reading = true;
        while (true) {
            if (have_reading) {
                csv.row(r, each, start, ++count);
                sum += r.deciwatts;
                lowest = std::min(lowest, r.deciwatts);
                highest = std::max(highest, r.deciwatts);
                last_row = r.mono_s;
            } else {
                r.unix_s = seconds(CLOCK_REALTIME);
                r.mono_s = seconds(CLOCK_MONOTONIC);
                if (stop_requested || r.mono_s >= end) break;
                csv.row(r, each, start, 0);
                ++gaps;
                last_row = r.mono_s;
            }
            have_reading = meters.next(std::min(end, last_row + kSilentSeconds), while_asleep, each);
            if (have_reading) r = total(each);
        }
    } catch (...) {
        report();
        throw;
    }
    report();
    return 0;
}

std::vector<std::string> find_ports(int expected) {
    std::vector<std::string> ports;
    for (const auto& entry : std::filesystem::directory_iterator("/dev"))
        if (entry.path().filename().string().rfind("ttyUSB", 0) == 0) ports.push_back(entry.path().string());
    std::sort(ports.begin(), ports.end());
    if (static_cast<int>(ports.size()) != expected) {
        std::string found;
        for (const std::string& port : ports) found += " " + port;
        throw std::runtime_error("found " + std::to_string(ports.size()) + " meter port(s):" + found + ", but this server needs " +
                                 std::to_string(expected) + ". Check the USB cables, or choose the number with --meters.");
    }
    return ports;
}

}  // namespace

int main(int argc, char** argv) {
    std::string label;
    std::vector<std::string> ports;
    int expected = kMeters;
    std::filesystem::path directory;
    double duration = std::numeric_limits<double>::infinity();
    const char* usage =
        "usage: wattsup_logger [--duration SECONDS] [--label NAME] [--data-dir DIR] [--meters N | --port DEVICE ...]\n"
        "Logs the summed power of all Watts Up meters to data/wattsup_<date>_<time>[_<label>].csv; without --duration,\n"
        "until Ctrl-C. Uses every /dev/ttyUSB* port and needs N of them (default 2); --port names them one by one.\n";
    const option options[] = {{"duration", required_argument, nullptr, 'd'}, {"label", required_argument, nullptr, 'l'},
                              {"data-dir", required_argument, nullptr, 'o'}, {"port", required_argument, nullptr, 'p'},
                              {"meters", required_argument, nullptr, 'm'},   {"help", no_argument, nullptr, 'h'},
                              {}};
    for (int c; (c = getopt_long(argc, argv, "", options, nullptr)) != -1;) {
        if (c == 'd') {
            char* rest;
            duration = std::strtod(optarg, &rest);
            if (*rest || rest == optarg || !(duration > 0)) {
                fprintf(stderr, "--duration must be a positive number of seconds\n");
                return 2;
            }
        } else if (c == 'l') {
            label = optarg;
            for (char& ch : label)
                if (!isalnum(static_cast<unsigned char>(ch)) && !std::strchr("_.-", ch)) ch = '-';
        } else if (c == 'o') {
            directory = optarg;
        } else if (c == 'p') {
            ports.push_back(optarg);
        } else if (c == 'm') {
            expected = std::atoi(optarg);
            if (expected < 1) {
                fprintf(stderr, "--meters must be at least 1\n");
                return 2;
            }
        } else {
            fputs(usage, c == 'h' ? stdout : stderr);
            return c == 'h' ? 0 : 2;
        }
    }
    if (optind < argc) {
        fputs(usage, stderr);
        return 2;
    }
    try {
        if (directory.empty()) directory = std::filesystem::read_symlink("/proc/self/exe").parent_path().parent_path() / "data";
        return run(ports.empty() ? find_ports(expected) : ports, directory, label, duration);
    } catch (const std::exception& error) {
        fprintf(stderr, "ERROR: %s\n", error.what());
        return 1;
    }
}
