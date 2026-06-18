#include <opencv2/opencv.hpp>
#include <bits/stdc++.h>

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

void apply_mask(cv::Mat& image, cv::Mat& mask, int h_min = 35, int h_max = 85, int s_min = 100, int v_min = 100) {
    for (int y = 0; y < image.rows; y++) {
        for (int x = 0; x < image.cols; x++) {
            cv::Vec3b pixel = image.at<cv::Vec3b>(y, x);
            
            if (pixel[0] >= h_min && pixel[0] <= h_max && pixel[1] >= s_min && pixel[2] >= v_min) {
                mask.at<uchar>(y, x) = 255;
            }
        }
    }
}

void erozja(cv::Mat& mask, cv::Mat& mask_eroded, int margines) {
    for (int y = margines; y < mask.rows - margines; y++) {
        for (int x = margines; x < mask.cols - margines; x++) {
            if (mask.at<uchar>(y, x) == 255) {
                bool dotykaCzarengo = false;
                
                for (int dy = -margines; dy <= margines; dy++) {
                    for (int dx = -margines; dx <= margines; dx++) {
                        if (mask.at<uchar>(y + dy, x + dx) == 0) {
                            dotykaCzarengo = true;
                            break; 
                        }
                    }
                    if (dotykaCzarengo) break;
                }
                
                if (dotykaCzarengo) {
                    mask_eroded.at<uchar>(y, x) = 0;
                }
            }
        }
    }
}

void dylacja(cv::Mat& mask, cv::Mat& mask_dilated, int margines) {
    for (int y = margines; y < mask.rows - margines; y++) {
        for (int x = margines; x < mask.cols - margines; x++) {
            if (mask.at<uchar>(y, x) == 0) {
                bool dotykaBialego = false;
                
                for (int dy = -margines; dy <= margines; dy++) {
                    for (int dx = -margines; dx <= margines; dx++) {
                        if (mask.at<uchar>(y + dy, x + dx) == 255) {
                            dotykaBialego = true;
                            break; 
                        }
                    }
                    if (dotykaBialego) break;
                }
                
                if (dotykaBialego) {
                    mask_dilated.at<uchar>(y, x) = 255;
                }
            }
        }
    }
}

std::vector<cv::Rect> znajdz_roi(const cv::Mat& mask) {
    std::vector<cv::Rect> znalezione_roi;
    cv::Mat robocza_maska = mask.clone();

    for (int y = 0; y < robocza_maska.rows; y++) {
        for (int x = 0; x < robocza_maska.cols; x++) {
            if (robocza_maska.at<uchar>(y, x) == 255) {
                int min_x = x, max_x = x;
                int min_y = y, max_y = y;
                int pole_powierzchni = 0;

                std::queue<cv::Point> kolejka;
                kolejka.push(cv::Point(x, y));
                robocza_maska.at<uchar>(y, x) = 0; 

                while (!kolejka.empty()) {
                    cv::Point p = kolejka.front();
                    kolejka.pop();
                    pole_powierzchni++; 

                    if (p.x < min_x) min_x = p.x;
                    if (p.x > max_x) max_x = p.x;
                    if (p.y < min_y) min_y = p.y;
                    if (p.y > max_y) max_y = p.y;

                    cv::Point sasiedzi[8] = {
                        cv::Point(p.x + 1, p.y),     cv::Point(p.x - 1, p.y),
                        cv::Point(p.x, p.y + 1),     cv::Point(p.x, p.y - 1),
                        cv::Point(p.x + 1, p.y + 1), cv::Point(p.x - 1, p.y - 1),
                        cv::Point(p.x + 1, p.y - 1), cv::Point(p.x - 1, p.y + 1)
                    };

                    for (int i = 0; i < 8; i++) {
                        cv::Point s = sasiedzi[i];
                        if (s.x >= 0 && s.x < robocza_maska.cols && s.y >= 0 && s.y < robocza_maska.rows) {
                            if (robocza_maska.at<uchar>(s.y, s.x) == 255) {
                                robocza_maska.at<uchar>(s.y, s.x) = 0;
                                kolejka.push(s);
                            }
                        }
                    }
                } 

                int width = max_x - min_x + 1;
                int height = max_y - min_y + 1;
                float aspect_ratio = (float)width / (float)height;
                float area_ramki = (float)(width * height);
                float wypelnienie = (float)pole_powierzchni / area_ramki;

                if (pole_powierzchni > 150 && pole_powierzchni < 10000) {
                    if (aspect_ratio > 0.35 && aspect_ratio < 1.65) {
                        if (wypelnienie > 0.63) {
                            znalezione_roi.push_back(cv::Rect(min_x, min_y, width, height));
                        }
                    }
                }
            }
        }
    }
    
    return znalezione_roi;
}

void onMouse(int event, int x, int y, int flags, void* userdata) {
    if (event == cv::EVENT_LBUTTONDOWN) {
        cv::Mat* image = static_cast<cv::Mat*>(userdata);
        if (y >= 0 && y < image->rows && x >= 0 && x < image->cols) {
            cv::Vec3b pixel = image->at<cv::Vec3b>(y, x);
            std::cout << "Kliknieto w (x=" << x << ", y=" << y << ")" 
                      << " -> HSV: " << (int)pixel[0] << ", " 
                      << (int)pixel[1] << ", " << (int)pixel[2] << std::endl;
        }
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

void rysuj_histogram_hue(const cv::Mat& hsv_image) {
    std::vector<cv::Mat> channels;
    cv::split(hsv_image, channels);
    cv::Mat hue = channels[0];

    int histSize = 180;
    float range[] = { 0, 180 };
    const float* histRange = { range };
    cv::Mat hist;

    cv::calcHist(&hue, 1, 0, cv::Mat(), hist, 1, &histSize, &histRange, true, false);

    int hist_w = 512, hist_h = 400;
    cv::normalize(hist, hist, 0, hist_h, cv::NORM_MINMAX, -1, cv::Mat());

    cv::Mat histImage(hist_h, hist_w, CV_8UC3, cv::Scalar(20, 20, 20));
    int bin_w = cvRound((double)hist_w / histSize);

    for (int i = 1; i < histSize; i++) {
        cv::Mat color_mat(1, 1, CV_8UC3, cv::Scalar(i, 200, 200));
        cv::cvtColor(color_mat, color_mat, cv::COLOR_HSV2BGR);
        cv::Vec3b bgr = color_mat.at<cv::Vec3b>(0, 0);

        cv::line(histImage, 
                 cv::Point(bin_w * (i - 1), hist_h - cvRound(hist.at<float>(i - 1))),
                 cv::Point(bin_w * (i), hist_h - cvRound(hist.at<float>(i))),
                 cv::Scalar(bgr[0], bgr[1], bgr[2]), 
                 2, cv::LINE_AA);
    }

    cv::putText(histImage, "Histogram HUE (0-179)", cv::Point(10, 30), 
                cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(255, 255, 255), 1);

    cv::imshow("Wykres Histogramu Hue", histImage);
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

double porownaj_przeskalowane_hu(const std::vector<double>& hu_A, const std::vector<double>& hu_B, int ilosc_momentow = 2) {
    double dystans = 0.0;
    int limit = std::min(ilosc_momentow, 7);

    for (int i = 0; i < limit; i++) {
        dystans += std::abs(hu_A[i] - hu_B[i]);
    }
    
    return dystans;
}

void rysuj_prostokat(cv::Mat& image, cv::Rect obszar, cv::Vec3b kolor, int grubosc = 2) {
    int x_poczatek = obszar.x;
    int y_poczatek = obszar.y;
    int x_koniec = obszar.x + obszar.width - 1;
    int y_koniec = obszar.y + obszar.height - 1;

    for (int t = 0; t < grubosc; ++t) {
        int y_gora = y_poczatek + t;
        int y_dol = y_koniec - t;

        for (int x = x_poczatek; x <= x_koniec; ++x) {
            if (x >= 0 && x < image.cols) {
                if (y_gora >= 0 && y_gora < image.rows) {
                    image.at<cv::Vec3b>(y_gora, x) = kolor;
                }
                if (y_dol >= 0 && y_dol < image.rows) {
                    image.at<cv::Vec3b>(y_dol, x) = kolor;
                }
            }
        }
    }

    for (int t = 0; t < grubosc; ++t) {
        int x_lewo = x_poczatek + t;
        int x_prawo = x_koniec - t;

        for (int y = y_poczatek; y <= y_koniec; ++y) {
            if (y >= 0 && y < image.rows) {
                if (x_lewo >= 0 && x_lewo < image.cols) {
                    image.at<cv::Vec3b>(y, x_lewo) = kolor;
                }
                if (x_prawo >= 0 && x_prawo < image.cols) {
                    image.at<cv::Vec3b>(y, x_prawo) = kolor;
                }
            }
        }
    }
}

int main() {
    std::string imagesDir = std::string(PROJECT_PATH) + "/images/";
    std::string imagePath = imagesDir + "vegan3.jpg";

    cv::Mat image = cv::imread(imagePath);

    if (image.empty()) {
        std::cerr << "Błąd: Nie można wczytać obrazu! Sprawdź ścieżkę: " << imagePath << std::endl;
        return -1;
    }

    rgb_to_hsv_full(image);


    cv::Mat mask = cv::Mat::zeros(image.rows, image.cols, CV_8UC1);
    apply_mask(image, mask, 20, 40, 110, 60);

    cv::namedWindow("MASKA", cv::WINDOW_NORMAL);
    cv::resizeWindow("MASKA", 800, 600);
    cv::imshow("MASKA", mask);

    std::vector<cv::Rect> lista_znacznikow = znajdz_roi(mask);
    cv::Mat obraz_wynikowy = cv::imread(imagePath);

    std::cout << "Znaleziono znacznikow: " << lista_znacznikow.size() << std::endl;


    for (size_t i = 0; i < lista_znacznikow.size(); i++) {
        cv::Rect obszar = lista_znacznikow[i] & cv::Rect(0, 0, image.cols, image.rows);
        if (obszar.width <= 0 || obszar.height <= 0) continue;

        cv::Mat wycinek = image(obszar).clone();

        cv::Mat mikro_maska = cv::Mat::zeros(wycinek.rows, wycinek.cols, CV_8UC1);
        apply_adaptive_mask_v(wycinek, mikro_maska, 20, 50, 20);
        
        cv::Mat po_dylacji = mikro_maska.clone();
        dylacja(mikro_maska, po_dylacji, 3);

        cv::Mat po_erozji = po_dylacji.clone();
        erozja(po_dylacji, po_erozji, 3);

        int biale_piksele = 0;
        for (int y = 0; y < mikro_maska.rows; y++) {
            for (int x = 0; x < mikro_maska.cols; x++) {
                if (mikro_maska.at<uchar>(y, x) > 0) { 
                    biale_piksele++;
                }
            }
        }
        float procent_wypelnienia = (float)biale_piksele / (mikro_maska.rows * mikro_maska.cols);

        const std::vector<double> V_LABEL_WZORZEC_Z_NAPISEM = { -0.041927, 0.149480, 1.317024, 1.885627 }; 
        const std::vector<double> V_LABEL_WZORZEC_BEZ_NAPISU = { 0.176305, 2.051832, 0.857857, 0.894140 }; 

        std::vector<double> hu_surowe = oblicz_niezmienniki_hu(mikro_maska);
        std::vector<double> hu_skalowane = przeskaluj_hu(hu_surowe);
        double wynik_z = porownaj_przeskalowane_hu(V_LABEL_WZORZEC_Z_NAPISEM, hu_skalowane, 2);
        double wynik_bez_napisu = porownaj_przeskalowane_hu(V_LABEL_WZORZEC_BEZ_NAPISU, hu_skalowane, 2);

        // if((procent_wypelnienia > 0.1) && procent_wypelnienia < 0.4) {
        //     rysuj_prostokat(obraz_wynikowy, obszar, cv::Vec3b(0, 0, 255), 3);
        // }

        if ((wynik_bez_napisu < 1.0) && (procent_wypelnienia > 0.1)) {
            std::cout << "Znacznik " << i << " jest logiem" << std::endl;
            rysuj_prostokat(obraz_wynikowy, obszar, cv::Vec3b(0, 0, 255), 3);
        } else {
            std::cout << "Znacznik " << i << " nie pasuje do żadnego wzorca." << std::endl;
        }

        // if ((wynik_z < 1.0) && (procent_wypelnienia > 0.0)) {
        //     std::cout << "Znacznik " << i << " jest logiem" << std::endl;
        //     rysuj_prostokat(obraz_wynikowy, obszar, cv::Vec3b(0, 0, 255), 3);
        // } else {
        //     std::cout << "Znacznik " << i << " nie pasuje do żadnego wzorca." << std::endl;
        // }



        cv::imshow("Wycinek", wycinek);
        cv::imshow("Analizowana maska", po_erozji);
        
        int key = cv::waitKey(0); 
        if (key == 27) break;
    }

    cv::imshow("Ostateczny Wynik", obraz_wynikowy);
    cv::waitKey(0);

    return 0;
}