#include <iostream>
#include <fstream>
#include <vector>
#include <cmath>
#include <random>
#include <algorithm>
#include <iomanip>
#include <stdexcept>

struct LayerParams { std::vector<float> W, b; };

struct PimConfig {
    bool enabled = false;
    double g_min = 1e-6, g_max = 100e-6, drift_nu = 0.045;
    double time_sec = 1.0, temp_k = 300.0, saf_rate = 0.0;
    int adc_bits = 8;
    unsigned seed = 42;
};

struct CalibParams { double alpha = 1.0, beta = 0.0; };

double compute_tops_per_w(int bits) {
    return 48.0 / (1.0 + 0.18 * std::pow(2.0, std::max(2, bits) - 2));
}

std::vector<float> analog_gemm(
    const std::vector<float>& W, int M, int K,
    const std::vector<float>& X_col, int N,
    const PimConfig& cfg, const std::vector<CalibParams>& layer_cals,
    int out_channels, bool apply_cal
) {
    std::vector<float> Y(M * N, 0.0f);
    if (!cfg.enabled) {
        for (int m = 0; m < M; ++m) {
            for (int n = 0; n < N; ++n) {
                double sum = 0.0;
                for (int k = 0; k < K; ++k) {
                    sum += static_cast<double>(W[m * K + k]) * static_cast<double>(X_col[k * N + n]);
                }
                Y[m * N + n] = static_cast<float>(sum);
            }
        }
        return Y;
    }

    double w_max = 1e-8;
    for (float v : W) w_max = std::max(w_max, static_cast<double>(std::abs(v)));

    double span = cfg.g_max - cfg.g_min;
    double drift = std::pow(std::max(1.0, cfg.time_sec), -cfg.drift_nu);
    double sigma_th = 0.25e-6 * std::sqrt(cfg.temp_k / 300.0);

    std::mt19937 gen(cfg.seed + static_cast<unsigned>(M) * 131u + static_cast<unsigned>(K) * 17u);
    std::normal_distribution<double> noise_dist(0.0, sigma_th);
    std::uniform_real_distribution<double> saf_dist(0.0, 1.0);

    std::vector<double> g_diff(M * K, 0.0);
    for (int i = 0; i < M * K; ++i) {
        double nw = std::max(-1.0, std::min(1.0, static_cast<double>(W[i]) / w_max));
        double gp = (nw >= 0.0) ? (cfg.g_min + nw * span) : cfg.g_min;
        double gn = (nw <  0.0) ? (cfg.g_min - nw * span) : cfg.g_min;
        gp = gp * drift + noise_dist(gen);
        gn = gn * drift + noise_dist(gen);
        double r = saf_dist(gen);
        if (r < cfg.saf_rate * 0.5) gp = cfg.g_min;
        else if (r < cfg.saf_rate)  gp = cfg.g_max;
        g_diff[i] = gp - gn;
    }

    double x_max = 1e-8;
    for (float v : X_col) x_max = std::max(x_max, static_cast<double>(std::abs(v)));

    int adc_levels = (1 << cfg.adc_bits) - 1;
    double i_full_scale = std::sqrt(static_cast<double>(K)) * span * 0.45;
    double adc_step = (2.0 * i_full_scale) / std::max(1, adc_levels);

    for (int m = 0; m < M; ++m) {
        int ch_idx = (out_channels > 0) ? (m % out_channels) : 0;
        CalibParams cp = (apply_cal && ch_idx < static_cast<int>(layer_cals.size()))
                         ? layer_cals[ch_idx] : CalibParams{1.0, 0.0};
        for (int n = 0; n < N; ++n) {
            double i_sum = 0.0;
            for (int k = 0; k < K; ++k) {
                i_sum += g_diff[m * K + k] * (static_cast<double>(X_col[k * N + n]) / x_max);
            }
            i_sum = std::max(-i_full_scale, std::min(i_full_scale, i_sum));
            double i_quant = std::round(i_sum / adc_step) * adc_step;
            double val = (i_quant / span) * w_max * x_max;
            if (apply_cal) val = cp.alpha * val + cp.beta;
            Y[m * N + n] = static_cast<float>(val);
        }
    }
    return Y;
}

std::vector<float> conv2d_layer(
    const std::vector<float>& in, int C_in, int H, int W,
    const LayerParams& lp, int C_out, int ksize, int stride, int pad, int groups,
    const PimConfig& cfg, const std::vector<CalibParams>& layer_cals, bool apply_cal,
    std::vector<float>& pre_relu_out, bool relu = true
) {
    int H_out = (H + 2 * pad - ksize) / stride + 1;
    int W_out = (W + 2 * pad - ksize) / stride + 1;
    int N = H_out * W_out;
    std::vector<float> out(C_out * N, 0.0f);
    pre_relu_out.resize(C_out * N, 0.0f);

    int c_in_per_g = C_in / groups;
    int c_out_per_g = C_out / groups;
    int K = c_in_per_g * ksize * ksize;

    for (int g = 0; g < groups; ++g) {
        std::vector<float> X_col(K * N, 0.0f);
        int row = 0;
        for (int c = 0; c < c_in_per_g; ++c) {
            int ic = g * c_in_per_g + c;
            for (int kh = 0; kh < ksize; ++kh) {
                for (int kw = 0; kw < ksize; ++kw) {
                    int col = 0;
                    for (int oh = 0; oh < H_out; ++oh) {
                        for (int ow = 0; ow < W_out; ++ow) {
                            int ih = oh * stride - pad + kh;
                            int iw = ow * stride - pad + kw;
                            X_col[row * N + col] = (ih >= 0 && ih < H && iw >= 0 && iw < W)
                                                   ? in[(ic * H + ih) * W + iw] : 0.0f;
                            ++col;
                        }
                    }
                    ++row;
                }
            }
        }
        std::vector<float> W_g(c_out_per_g * K);
        std::copy(lp.W.begin() + g * c_out_per_g * K,
                  lp.W.begin() + (g + 1) * c_out_per_g * K, W_g.begin());

        PimConfig g_cfg = cfg;
        g_cfg.seed += static_cast<unsigned>(g) * 31u;
        auto Y_g = analog_gemm(W_g, c_out_per_g, K, X_col, N, g_cfg, layer_cals, C_out, false);

        for (int oc = 0; oc < c_out_per_g; ++oc) {
            int real_oc = g * c_out_per_g + oc;
            float bias = lp.b[real_oc];
            CalibParams cp = (apply_cal && real_oc < static_cast<int>(layer_cals.size()))
                             ? layer_cals[real_oc] : CalibParams{1.0, 0.0};
            for (int idx = 0; idx < N; ++idx) {
                double v = static_cast<double>(Y_g[oc * N + idx]) + static_cast<double>(bias);
                if (apply_cal) v = cp.alpha * v + cp.beta;
                pre_relu_out[real_oc * N + idx] = static_cast<float>(v);
                if (relu && v < 0.0) v = 0.0;
                out[real_oc * N + idx] = static_cast<float>(v);
            }
        }
    }
    return out;
}

struct Trace {
    std::vector<std::vector<float>> pre_act;
    int pred;
};

Trace forward_one(
    const std::vector<float>& img, const std::vector<LayerParams>& L,
    const PimConfig& cfg, const std::vector<std::vector<CalibParams>>& cals, bool apply_cal
) {
    Trace tr; tr.pre_act.resize(8);
    auto x0 = conv2d_layer(img, 1, 64, 64, L[0], 16, 3, 2, 1, 1, cfg, cals[0], apply_cal, tr.pre_act[0], true);
    auto x1 = conv2d_layer(x0, 16, 32, 32, L[1], 16, 3, 2, 1, 16, cfg, cals[1], apply_cal, tr.pre_act[1], true);
    auto x2 = conv2d_layer(x1, 16, 16, 16, L[2], 32, 1, 1, 0, 1, cfg, cals[2], apply_cal, tr.pre_act[2], true);
    auto x3 = conv2d_layer(x2, 32, 16, 16, L[3], 32, 3, 2, 1, 32, cfg, cals[3], apply_cal, tr.pre_act[3], true);
    auto x4 = conv2d_layer(x3, 32, 8, 8, L[4], 64, 1, 1, 0, 1, cfg, cals[4], apply_cal, tr.pre_act[4], true);
    auto x5 = conv2d_layer(x4, 64, 8, 8, L[5], 64, 3, 2, 1, 64, cfg, cals[5], apply_cal, tr.pre_act[5], true);
    auto x6 = conv2d_layer(x5, 64, 4, 4, L[6], 128, 1, 1, 0, 1, cfg, cals[6], apply_cal, tr.pre_act[6], true);

    std::vector<float> gap(128, 0.0f);
    for (int c = 0; c < 128; ++c) {
        double s = 0.0;
        for (int i = 0; i < 16; ++i) s += static_cast<double>(x6[c * 16 + i]);
        gap[c] = static_cast<float>(s / 16.0);
    }

    std::vector<CalibParams> dummy;
    auto logits = analog_gemm(L[7].W, 9, 128, gap, 1, cfg, dummy, 9, false);
    for (int i = 0; i < 9; ++i) {
        double v = static_cast<double>(logits[i]) + static_cast<double>(L[7].b[i]);
        if (apply_cal && i < static_cast<int>(cals[7].size())) {
            v = cals[7][i].alpha * v + cals[7][i].beta;
        }
        logits[i] = static_cast<float>(v);
    }
    tr.pre_act[7] = logits;
    tr.pred = static_cast<int>(std::max_element(logits.begin(), logits.end()) - logits.begin());
    return tr;
}

std::vector<std::vector<CalibParams>> fit_calibration(
    const std::vector<std::vector<float>>& X, const std::vector<LayerParams>& L,
    const PimConfig& cfg, int n_calib
) {
    PimConfig ideal_cfg; ideal_cfg.enabled = false;
    std::vector<std::vector<CalibParams>> cals(8);
    const int ch_counts[8] = {16, 16, 32, 32, 64, 64, 128, 9};
    for (int l = 0; l < 8; ++l) cals[l].assign(ch_counts[l], CalibParams{1.0, 0.0});

    int limit = std::min(n_calib, static_cast<int>(X.size()));
    std::vector<std::vector<Trace>> traces_id(limit), traces_pim(limit);
    for (int i = 0; i < limit; ++i) {
        traces_id[i]  = {forward_one(X[i], L, ideal_cfg, cals, false)};
        traces_pim[i] = {forward_one(X[i], L, cfg, cals, false)};
    }

    for (int layer_idx = 0; layer_idx < 8; ++layer_idx) {
        int C = ch_counts[layer_idx];
        for (int c = 0; c < C; ++c) {
            double sum_x = 0.0, sum_y = 0.0, sum_xx = 0.0, sum_xy = 0.0, count = 0.0;
            for (int i = 0; i < limit; ++i) {
                const auto& v_id  = traces_id[i][0].pre_act[layer_idx];
                const auto& v_pim = traces_pim[i][0].pre_act[layer_idx];
                int spatial = static_cast<int>(v_id.size()) / C;
                for (int s = 0; s < spatial; ++s) {
                    size_t idx = static_cast<size_t>(c * spatial + s);
                    if (idx < v_id.size() && idx < v_pim.size()) {
                        double x = static_cast<double>(v_pim[idx]);
                        double y = static_cast<double>(v_id[idx]);
                        sum_x += x; sum_y += y; sum_xx += x * x; sum_xy += x * y; count += 1.0;
                    }
                }
            }
            if (count > 1.0) {
                double mean_x = sum_x / count;
                double mean_y = sum_y / count;
                double var_x = std::max(0.0, (sum_xx / count) - mean_x * mean_x);
                double cov_xy = (sum_xy / count) - mean_x * mean_y;
                double alpha = (var_x > 1e-12) ? (cov_xy / (var_x + 1e-8)) : 1.0;
                alpha = std::max(0.25, std::min(4.0, alpha));
                cals[layer_idx][c] = {alpha, mean_y - alpha * mean_x};
            }
        }
    }
    return cals;
}

int main() {
    std::ifstream wf("data/nano_cim_weights.bin", std::ios::binary);
    if (!wf) { std::cerr << "Error opening data/nano_cim_weights.bin\n"; return 1; }

    std::vector<LayerParams> L(8);
    size_t total_params = 0;
    for (int i = 0; i < 8; ++i) {
        int ws = 0, bs = 0;
        wf.read(reinterpret_cast<char*>(&ws), 4);
        wf.read(reinterpret_cast<char*>(&bs), 4);
        L[i].W.resize(ws);
        L[i].b.resize(bs);
        wf.read(reinterpret_cast<char*>(L[i].W.data()), ws * 4);
        wf.read(reinterpret_cast<char*>(L[i].b.data()), bs * 4);
        total_params += static_cast<size_t>(ws + bs);
    }

    std::ifstream df("data/nano_cim_wafers.bin", std::ios::binary);
    if (!df) { std::cerr << "Error opening data/nano_cim_wafers.bin\n"; return 1; }

    int N = 0, C = 0, H = 0, W = 0;
    df.read(reinterpret_cast<char*>(&N), 4);
    df.read(reinterpret_cast<char*>(&C), 4);
    df.read(reinterpret_cast<char*>(&H), 4);
    df.read(reinterpret_cast<char*>(&W), 4);

    std::vector<std::vector<float>> X(N, std::vector<float>(C * H * W));
    std::vector<int> y(N);
    for (int i = 0; i < N; ++i) df.read(reinterpret_cast<char*>(X[i].data()), C * H * W * 4);
    df.read(reinterpret_cast<char*>(y.data()), N * 4);

    PimConfig dig; dig.enabled = false;
    std::vector<std::vector<CalibParams>> empty_cal(8);
    int correct_fp32 = 0;
    for (int i = 0; i < N; ++i) {
        if (forward_one(X[i], L, dig, empty_cal, false).pred == y[i]) correct_fp32++;
    }

    std::cout << "Total Parameters: " << total_params
              << " | Wafers: " << N << " (" << C << "x" << H << "x" << W << ")\n";
    std::cout << "Digital FP32 Accuracy: " << std::fixed << std::setprecision(2)
              << (100.0 * correct_fp32 / N) << "% (" << correct_fp32 << "/" << N << ")\n";

    std::ofstream csv("results/pim_sweep.csv");
    csv << "experiment,adc_bits,temp_k,time_sec,saf_rate,acc_uncal,acc_cal,tops_per_w\n";

    for (int bits : {2, 3, 4, 5, 6, 8}) {
        PimConfig cfg; cfg.enabled = true; cfg.adc_bits = bits; cfg.temp_k = 350.0;
        cfg.time_sec = 3600.0; cfg.saf_rate = 0.01; cfg.seed = 42;
        auto cals = fit_calibration(X, L, cfg, 18);
        int c_uncal = 0, c_cal = 0;
        for (int i = 0; i < N; ++i) {
            if (forward_one(X[i], L, cfg, empty_cal, false).pred == y[i]) c_uncal++;
            if (forward_one(X[i], L, cfg, cals, true).pred == y[i]) c_cal++;
        }
        double tops_w = compute_tops_per_w(bits);
        csv << "adc_sweep," << bits << ",350,3600,0.01,"
            << (100.0 * c_uncal / N) << "," << (100.0 * c_cal / N) << "," << tops_w << "\n";
    }

    for (double temp : {300.0, 340.0, 380.0}) {
        for (double t_sec : {1.0, 60.0, 3600.0, 86400.0, 2592000.0}) {
            PimConfig cfg; cfg.enabled = true; cfg.adc_bits = 6; cfg.temp_k = temp;
            cfg.time_sec = t_sec; cfg.saf_rate = 0.01; cfg.seed = 42;
            auto cals = fit_calibration(X, L, cfg, 18);
            int c_uncal = 0, c_cal = 0;
            for (int i = 0; i < N; ++i) {
                if (forward_one(X[i], L, cfg, empty_cal, false).pred == y[i]) c_uncal++;
                if (forward_one(X[i], L, cfg, cals, true).pred == y[i]) c_cal++;
            }
            csv << "drift_temp_sweep,6,"
                << temp << "," << t_sec << ",0.01,"
                << (100.0 * c_uncal / N) << "," << (100.0 * c_cal / N) << "," << compute_tops_per_w(6) << "\n";
        }
    }

    PimConfig stress; stress.enabled = true; stress.adc_bits = 4; stress.temp_k = 360.0;
    stress.time_sec = 86400.0; stress.saf_rate = 0.02; stress.seed = 42;
    auto stress_cals = fit_calibration(X, L, stress, 18);
    std::vector<int> tot_c(9, 0), fp32_c(9, 0), uncal_c(9, 0), cal_c(9, 0);
    for (int i = 0; i < N; ++i) {
        int cls = y[i]; tot_c[cls]++;
        if (forward_one(X[i], L, dig, empty_cal, false).pred == cls) fp32_c[cls]++;
        if (forward_one(X[i], L, stress, empty_cal, false).pred == cls) uncal_c[cls]++;
        if (forward_one(X[i], L, stress, stress_cals, true).pred == cls) cal_c[cls]++;
    }

    std::ofstream ccsv("results/class_vulnerability.csv");
    ccsv << "class_id,fp32_acc,uncal_acc,cal_acc\n";
    for (int c = 0; c < 9; ++c) {
        ccsv << c << ","
             << (100.0 * fp32_c[c] / std::max(1, tot_c[c])) << ","
             << (100.0 * uncal_c[c] / std::max(1, tot_c[c])) << ","
             << (100.0 * cal_c[c] / std::max(1, tot_c[c])) << "\n";
    }
    return 0;
}
