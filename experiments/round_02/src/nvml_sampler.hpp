#pragma once
#include <nvml.h>
#include <thread>
#include <atomic>
#include <vector>
#include <mutex>
#include <chrono>
#include <cstdio>
#include <cmath>
#include <algorithm>

struct NvmlSample {
    double t_ms;
    int gpu_id;
    unsigned int sm_clock_mhz;
    unsigned int mem_clock_mhz;
    unsigned int power_mw;
    unsigned int temp_c;
    unsigned long long throttle_reasons;
};

struct NvmlWindowStats {
    double mean_sm_clock_mhz = 0.0;
    double median_sm_clock_mhz = 0.0;
    double mean_mem_clock_mhz = 0.0;
    double mean_power_w = 0.0;
    double max_power_w = 0.0;
    double mean_temp_c = 0.0;
    double max_temp_c = 0.0;
    double throttle_frac = 0.0;
    int sample_count = 0;
};

class NvmlSampler {
public:
    NvmlSampler(int ngpu = 4, int interval_ms = 10)
        : ngpu_(ngpu), interval_ms_(interval_ms), running_(false) {
        nvmlReturn_t r = nvmlInit_v2();
        if (r != NVML_SUCCESS) {
            fprintf(stderr, "nvmlInit_v2 failed: %s\n", nvmlErrorString(r));
            inited_ = false;
            return;
        }
        inited_ = true;
        devs_.resize(ngpu_);
        for (int g = 0; g < ngpu_; ++g) {
            nvmlDeviceGetHandleByIndex_v2(g, &devs_[g]);
        }
        t_origin_ = std::chrono::steady_clock::now();
    }

    ~NvmlSampler() {
        stop();
        if (inited_) nvmlShutdown();
    }

    double now_ms() const {
        return std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_origin_).count();
    }

    void start() {
        if (!inited_ || running_.load()) return;
        running_.store(true);
        thr_ = std::thread([this]() {
            while (running_.load()) {
                double t = now_ms();
                std::vector<NvmlSample> batch;
                batch.reserve(ngpu_);
                for (int g = 0; g < ngpu_; ++g) {
                    NvmlSample s{};
                    s.t_ms = t;
                    s.gpu_id = g;
                    nvmlDeviceGetClockInfo(devs_[g], NVML_CLOCK_SM, &s.sm_clock_mhz);
                    nvmlDeviceGetClockInfo(devs_[g], NVML_CLOCK_MEM, &s.mem_clock_mhz);
                    nvmlDeviceGetPowerUsage(devs_[g], &s.power_mw);
                    nvmlDeviceGetTemperature(devs_[g], NVML_TEMPERATURE_GPU, &s.temp_c);
                    nvmlDeviceGetCurrentClocksEventReasons(devs_[g], &s.throttle_reasons);
                    batch.push_back(s);
                }
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    samples_.insert(samples_.end(), batch.begin(), batch.end());
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(interval_ms_));
            }
        });
    }

    void stop() {
        if (!running_.load()) return;
        running_.store(false);
        if (thr_.joinable()) thr_.join();
    }

    void clear() {
        std::lock_guard<std::mutex> lk(mu_);
        samples_.clear();
    }

    std::vector<NvmlWindowStats> summarize_window(double t0_ms, double t1_ms) {
        std::vector<NvmlWindowStats> out(ngpu_);
        std::vector<std::vector<double>> sm_clks(ngpu_);
        std::lock_guard<std::mutex> lk(mu_);
        for (const auto& s : samples_) {
            if (s.t_ms < t0_ms || s.t_ms > t1_ms) continue;
            int g = s.gpu_id;
            if (g < 0 || g >= ngpu_) continue;
            auto& st = out[g];
            st.mean_sm_clock_mhz += s.sm_clock_mhz;
            st.mean_mem_clock_mhz += s.mem_clock_mhz;
            double pw = s.power_mw / 1000.0;
            st.mean_power_w += pw;
            if (pw > st.max_power_w) st.max_power_w = pw;
            st.mean_temp_c += s.temp_c;
            if (s.temp_c > st.max_temp_c) st.max_temp_c = s.temp_c;
            // Non-idle throttle reasons (exclude GPU Idle bit 0x1 and Applications Clocks 0x2)
            unsigned long long real_thr = s.throttle_reasons & ~0x3ULL;
            if (real_thr != 0) st.throttle_frac += 1.0;
            st.sample_count++;
            sm_clks[g].push_back((double)s.sm_clock_mhz);
        }
        for (int g = 0; g < ngpu_; ++g) {
            auto& st = out[g];
            if (st.sample_count > 0) {
                st.mean_sm_clock_mhz /= st.sample_count;
                st.mean_mem_clock_mhz /= st.sample_count;
                st.mean_power_w /= st.sample_count;
                st.mean_temp_c /= st.sample_count;
                st.throttle_frac /= st.sample_count;
                std::sort(sm_clks[g].begin(), sm_clks[g].end());
                size_t n = sm_clks[g].size();
                st.median_sm_clock_mhz = (n % 2) ? sm_clks[g][n / 2] : 0.5 * (sm_clks[g][n / 2 - 1] + sm_clks[g][n / 2]);
            }
        }
        return out;
    }

private:
    int ngpu_;
    int interval_ms_;
    bool inited_ = false;
    std::atomic<bool> running_;
    std::vector<nvmlDevice_t> devs_;
    std::chrono::steady_clock::time_point t_origin_;
    std::thread thr_;
    std::mutex mu_;
    std::vector<NvmlSample> samples_;
};
