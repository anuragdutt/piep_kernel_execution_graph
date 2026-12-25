// Log whole-server power from the Watts Up Pro to a CSV file, with as little load on the server as possible.
//
//   Build:                    g++ -O2 -std=c++17 -o power_measurement/wattsup_logger power_measurement/wattsup_logger.cpp
//   Log for 60 seconds:       power_measurement/wattsup_logger --duration 60 --label idle
//   Log until Ctrl-C or kill: power_measurement/wattsup_logger
//
// Every run writes a new file, data/wattsup_<date>_<time>[_<label>].csv, with one row per meter reading (one a second):
//   time, unix_time_s   when the reading arrived
//   elapsed_s           seconds since the first row, from a clock that is never adjusted
//   wall_power_w        power of everything plugged into the meter
//   wall_energy_wh      the meter's own running energy counter (0.1 Wh steps, not reset by this program)
//   meter_reading       number of the reading. If the meter is silent for 3 s, a row with empty fields marks the gap.
//
// Why it costs so little: the kernel collects the characters and wakes this program only when a whole record has arrived
// (canonical terminal input with ';' as the end-of-line character). It then does one read and one write and sleeps again.
// It reads no GPU or CPU counters; power_logger.py does. Only one program can read the meter at a time.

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
#include <stdexcept>
#include <string>

namespace {

constexpr double kSilentSeconds = 3.0;   // the meter normally reports every second
constexpr double kStartSeconds = 4.0;    // how long to wait for the first reading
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

    // Sleep until the next reading. False at the deadline (monotonic seconds) or when asked to stop.
    bool next(double deadline, const sigset_t& signals_while_asleep, Reading& reading) {
        while (!stop_requested) {
            double left = deadline - seconds(CLOCK_MONOTONIC);
            if (left <= 0) return false;
            left = std::min(left, 1e6);
            timespec timeout{static_cast<time_t>(left), static_cast<long>((left - std::floor(left)) * 1e9)};
            pollfd request{fd_, POLLIN, 0};
            int ready = ppoll(&request, 1, &timeout, &signals_while_asleep);
            if (ready < 0 && errno != EINTR) throw system_error("waiting for " + port_);
            if (ready <= 0) continue;
            reading.unix_s = seconds(CLOCK_REALTIME);
            reading.mono_s = seconds(CLOCK_MONOTONIC);
            char record[4096];
            ssize_t length = read(fd_, record, sizeof record);
            if (length < 0 && (errno == EAGAIN || errno == EINTR)) continue;
            if (length <= 0) throw std::runtime_error("lost the meter on " + port_ + " (unplugged?)");
            if (parse(record, length, reading)) return true;
        }
        return false;
    }

private:
    std::string port_;
    int fd_ = -1;
};

class CsvFile {
public:
    CsvFile(const std::filesystem::path& directory, const std::string& label, double unix_s) {
        std::filesystem::create_directories(directory);
        char stamp[32];
        time_t t = static_cast<time_t>(unix_s);
        strftime(stamp, sizeof stamp, "%Y-%m-%d_%H-%M-%S", localtime(&t));
        path = directory / ("wattsup_" + std::string(stamp) + (label.empty() ? "" : "_" + label) + ".csv");
        fd_ = open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_APPEND | O_CLOEXEC, 0644);  // never overwrite a run
        if (fd_ < 0) throw system_error("cannot create " + path.string());
        put("time,unix_time_s,elapsed_s,wall_power_w,wall_energy_wh,meter_reading\n");
    }
    ~CsvFile() { close(fd_); }

    // number 0 marks a gap: the time columns only
    void row(const Reading& r, double start_mono_s, long number) {
        char line[160], date[24], zone[8], energy[24] = "";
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
            snprintf(line + n, sizeof line - n, ",,\n");
        } else {
            if (r.deciwatt_hours >= 0) snprintf(energy, sizeof energy, "%.1f", r.deciwatt_hours / 10.0);
            snprintf(line + n, sizeof line - n, "%.1f,%s,%ld\n", r.deciwatts / 10.0, energy, number);
        }
        put(line);
    }

    std::filesystem::path path;

private:
    void put(const char* text) {
        ssize_t length = static_cast<ssize_t>(std::strlen(text));
        if (write(fd_, text, length) != length) throw system_error("cannot write " + path.string());
    }
    int fd_ = -1;
};

int run(const std::string& port, const std::filesystem::path& directory, const std::string& label, double duration) {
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

    Meter meter(port);
    Reading r{};
    if (!meter.next(seconds(CLOCK_MONOTONIC) + kStartSeconds, while_asleep, r)) {
        if (stop_requested) return 130;
        meter.start_logging();  // the meter normally streams already
        if (!meter.next(seconds(CLOCK_MONOTONIC) + kStartSeconds, while_asleep, r)) {
            if (stop_requested) return 130;
            throw std::runtime_error("no reading from the Watts Up on " + port);
        }
    }

    CsvFile csv(directory, label, r.unix_s);
    printf("logging to %s\n", csv.path.c_str());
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
        if (gaps) printf("WARNING: the meter was silent; %ld empty rows mark the gaps\n", gaps);
        printf("this logger used %.1f ms of CPU time and woke up %ld times\nsaved %s\n", cpu_ms, used.ru_nvcsw,
               csv.path.c_str());
    };
    try {
        bool have_reading = true;
        while (true) {
            if (have_reading) {
                csv.row(r, start, ++count);
                sum += r.deciwatts;
                lowest = std::min(lowest, r.deciwatts);
                highest = std::max(highest, r.deciwatts);
                last_row = r.mono_s;
            } else {
                r.unix_s = seconds(CLOCK_REALTIME);
                r.mono_s = seconds(CLOCK_MONOTONIC);
                if (stop_requested || r.mono_s >= end) break;
                csv.row(r, start, 0);
                ++gaps;
                last_row = r.mono_s;
            }
            have_reading = meter.next(std::min(end, last_row + kSilentSeconds), while_asleep, r);
        }
    } catch (...) {
        report();
        throw;
    }
    report();
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    std::string port = "/dev/ttyUSB0", label;
    std::filesystem::path directory;
    double duration = std::numeric_limits<double>::infinity();
    const char* usage =
        "usage: wattsup_logger [--duration SECONDS] [--label NAME] [--data-dir DIR] [--port DEVICE]\n"
        "Logs Watts Up power to data/wattsup_<date>_<time>[_<label>].csv; without --duration, until Ctrl-C.\n";
    const option options[] = {{"duration", required_argument, nullptr, 'd'}, {"label", required_argument, nullptr, 'l'},
                              {"data-dir", required_argument, nullptr, 'o'}, {"port", required_argument, nullptr, 'p'},
                              {"help", no_argument, nullptr, 'h'},           {}};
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
            port = optarg;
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
        return run(port, directory, label, duration);
    } catch (const std::exception& error) {
        fprintf(stderr, "ERROR: %s\n", error.what());
        return 1;
    }
}
