#include <opencv2/opencv.hpp>
#include <bits/stdc++.h>
#include <iomanip> 
#include <iostream>
#include <vector>
#include <cmath>

using namespace std;

void rgb_to_hsv_px(uchar r_in, uchar g_in, uchar b_in, uchar& h_out, uchar& s_out, uchar& v_out) {
    double r = r_in / 255.0;
    double g = g_in / 255.0;
    double b = b_in / 255.0;

    double cmax = max(r, max(g, b));
    double cmin = min(r, min(g, b));
    double diff = cmax - cmin;
    double h = -1, s = -1;

    if (cmax == cmin)
        h = 0;
    else if (cmax == r)
        h = fmod(60 * ((g - b) / diff) + 360, 360);
    else if (cmax == g)
        h = fmod(60 * ((b - r) / diff) + 120, 360);
    else if (cmax == b)
        h = fmod(60 * ((r - g) / diff) + 240, 360);

    if (cmax == 0) {
        s = 0;
    } else {
        s = diff / cmax; 
    }

    double v = cmax;

    h_out = static_cast<uchar>(h / 2.0);      
    s_out = static_cast<uchar>(s * 255.0);    
    v_out = static_cast<uchar>(v * 255.0);    
}

void rgb_to_hsv_full(cv::Mat& image) {
    cv::MatIterator_<cv::Vec3b> it = image.begin<cv::Vec3b>();
    cv::MatIterator_<cv::Vec3b> end = image.end<cv::Vec3b>();

    for (; it != end; ++it) {
        uchar b = (*it)[0];
        uchar g = (*it)[1];
        uchar r = (*it)[2];

        uchar h, s, v;

        rgb_to_hsv_px(r, g, b, h, s, v);

        (*it)[0] = h; 
        (*it)[1] = s;
        (*it)[2] = v;
    }
}

void apply_adaptive_mask_v(cv::Mat& wycinek, cv::Mat& mask, int h_min = 25, int h_max = 45, int v_offset = 20) {
    long suma_v = 0;
    for (int y = 0; y < wycinek.rows; y++) {
        for (int x = 0; x < wycinek.cols; x++) {
            suma_v += wycinek.at<cv::Vec3b>(y, x)[2]; 
        }
    }
    int srednie_v = suma_v / (wycinek.rows * wycinek.cols);

    for (int y = 0; y < wycinek.rows; y++) {
        for (int x = 0; x < wycinek.cols; x++) {
            cv::Vec3b pixel = wycinek.at<cv::Vec3b>(y, x);
            
            if (pixel[0] >= h_min && pixel[0] <= h_max && pixel[2] < (srednie_v - v_offset)) { 
                mask.at<uchar>(y, x) = 255; 
            } else {
                mask.at<uchar>(y, x) = 0;   
            }
        }
    }
}

std::vector<double> oblicz_niezmienniki_hu(const cv::Mat& maska) {
    std::vector<double> hu(7, 0.0);

    double m00 = 0.0, m10 = 0.0, m01 = 0.0;
    
    for (int y = 0; y < maska.rows; y++) {
        for (int x = 0; x < maska.cols; x++) {
            if (maska.at<uchar>(y, x) == 255) {
                m00 += 1.0;
                m10 += x;
                m01 += y;
            }
        }
    }

    if (m00 == 0) return hu;

    double cx = m10 / m00;
    double cy = m01 / m00;

    double mu20 = 0.0, mu02 = 0.0, mu11 = 0.0;
    double mu30 = 0.0, mu03 = 0.0, mu21 = 0.0, mu12 = 0.0;

    for (int y = 0; y < maska.rows; y++) {
        for (int x = 0; x < maska.cols; x++) {
            if (maska.at<uchar>(y, x) == 255) {
                double dx = x - cx;
                double dy = y - cy;
                
                mu20 += dx * dx;
                mu02 += dy * dy;
                mu11 += dx * dy;
                
                mu30 += dx * dx * dx;
                mu03 += dy * dy * dy;
                mu21 += dx * dx * dy;
                mu12 += dx * dy * dy;
            }
        }
    }

    double eta20 = mu20 / std::pow(m00, 2.0);
    double eta02 = mu02 / std::pow(m00, 2.0);
    double eta11 = mu11 / std::pow(m00, 2.0);
    
    double eta30 = mu30 / std::pow(m00, 2.5);
    double eta03 = mu03 / std::pow(m00, 2.5);
    double eta21 = mu21 / std::pow(m00, 2.5);
    double eta12 = mu12 / std::pow(m00, 2.5);

    hu[0] = eta20 + eta02;
    hu[1] = std::pow(eta20 - eta02, 2) + 4.0 * std::pow(eta11, 2);
    hu[2] = std::pow(eta30 - 3.0 * eta12, 2) + std::pow(3.0 * eta21 - eta03, 2);
    hu[3] = std::pow(eta30 + eta12, 2) + std::pow(eta21 + eta03, 2);
    hu[4] = (eta30 - 3.0 * eta12) * (eta30 + eta12) * (std::pow(eta30 + eta12, 2) - 3.0 * std::pow(eta21 + eta03, 2)) +
            (3.0 * eta21 - eta03) * (eta21 + eta03) * (3.0 * std::pow(eta30 + eta12, 2) - std::pow(eta21 + eta03, 2));
    hu[5] = (eta20 - eta02) * (std::pow(eta30 + eta12, 2) - std::pow(eta21 + eta03, 2)) +
            4.0 * eta11 * (eta30 + eta12) * (eta21 + eta03);
    hu[6] = (3.0 * eta21 - eta03) * (eta30 + eta12) * (std::pow(eta30 + eta12, 2) - 3.0 * std::pow(eta21 + eta03, 2)) -
            (eta30 - 3.0 * eta12) * (eta21 + eta03) * (3.0 * std::pow(eta30 + eta12, 2) - std::pow(eta21 + eta03, 2));

    return hu;
}

std::vector<double> przeskaluj_hu(const std::vector<double>& hu_surowe) {
    std::vector<double> hu_skalowane(7, 0.0);
    
    for (int i = 0; i < 7; i++) {
        if (std::abs(hu_surowe[i]) > 1e-12) {
            hu_skalowane[i] = -1.0 * std::copysign(1.0, hu_surowe[i]) * std::log10(std::abs(hu_surowe[i]));
        } else {
            hu_skalowane[i] = 0.0;
        }
    }
    
    return hu_skalowane;
}

int main() {
    std::string imagePath = "/home/bartosz/POBR_proj/images/wzorzec2.png";
    cv::Mat wzorzec = cv::imread(imagePath);
    if (wzorzec.empty()) return -1;

    std::vector<double> surowe = oblicz_niezmienniki_hu(wzorzec);
    std::vector<double> skalowane = przeskaluj_hu(surowe);

    std::cout << "\n=== SKOPIUJ PONIŻSZE DO KODU ===" << std::endl;
    std::cout << "const std::vector<double> V_LABEL_WZORZEC = { ";
    for (int i = 0; i < 4; i++) { 
        std::cout << std::fixed << std::setprecision(6) << skalowane[i];
        if (i < 3) std::cout << ", ";
    }
    std::cout << " };" << std::endl;
    std::cout << "================================" << std::endl;

    return 0;
}