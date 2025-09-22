#include <opencv2/opencv.hpp>
#include <iostream>
#include <vector>
#include <utility>   // pair
#include <cstdlib>   // system()

using namespace cv;
using namespace std;

// ------------------------- 自动生成数字模板 -------------------------
/*void generateDigitTemplates(const string& saveDir) {
    string cmd = "mkdir -p " + saveDir; // Linux 下创建文件夹
    system(cmd.c_str());

    vector<double> scales   = {1.0, 1.2, 1.5};   // 字体缩放比例
    vector<int> thicknesses = {2, 3, 4, 5};      // 笔画粗细
    vector<int> angles      = {-15, -10, -5, 0, 5, 10, 15}; // 倾斜角度

    for (int d = 0; d <= 9; d++) {
        for (double scale : scales) {
            for (int thick : thicknesses) {
                // 先画到一个黑底图
                Mat base = Mat::zeros(60, 40, CV_8UC1);
                putText(base, to_string(d), Point(5, 45),
                        FONT_HERSHEY_SIMPLEX, scale, Scalar(255), thick);

                for (int ang : angles) {
                    // 旋转
                    Point2f center(base.cols / 2.0F, base.rows / 2.0F);
                    Mat rotMat = getRotationMatrix2D(center, ang, 1.0);
                    Mat rotated;
                    warpAffine(base, rotated, rotMat, base.size(),
                               INTER_LINEAR, BORDER_CONSTANT, Scalar(0));

                    // 统一尺寸 30x50
                    resize(rotated, rotated, Size(30, 50));

                    // 保存
                    string path = saveDir + "/" + to_string(d) +
                                  "_s" + to_string(int(scale*10)) +
                                  "_t" + to_string(thick) +
                                  "_a" + to_string(ang) + ".png";
                    imwrite(path, rotated);
                }
            }
        }
    }
    cout << "✅ 大量模板已保存到 " << saveDir << endl;
}*/


// ------------------------- 灯条检测 + 配对流程 -------------------------
pair<Rect, Rect> detectAndPairLightBars(const Mat& srcImg) {
    // ---------- 灯条检测 ----------
    vector<Mat> channels;
    split(srcImg, channels);
    Mat colorDiff = channels[0] - channels[2];  // 蓝 - 红

    double maxVal;
    minMaxLoc(colorDiff, 0, &maxVal);
    Mat binary;
    threshold(colorDiff, binary, 0.5 * maxVal, 255, THRESH_BINARY);

    vector<vector<Point>> contours;
    vector<Vec4i> hierarchy;
    findContours(binary, contours, hierarchy, RETR_TREE, CHAIN_APPROX_SIMPLE);

    vector<Rect> bars;
    for (size_t i = 0; i < contours.size(); i++) {
        if (hierarchy[i][3] != -1) { // 有父轮廓 -> 黑色被白色包围
            Rect rect = boundingRect(contours[i]);
            float ratio = (float)rect.height / rect.width;
            if (ratio > 1.5 && rect.height > 15 && rect.area() > 80) {
                bars.push_back(rect);
            }
        }
    }

    // ---------- 灯条配对 ----------
    Rect best1, best2;
    if (bars.size() >= 2) {
        double minDiff = 1e9;
        for (size_t i = 0; i < bars.size(); i++) {
            for (size_t j = i + 1; j < bars.size(); j++) {
                double yDiff = abs(bars[i].y - bars[j].y);
                double hDiff = abs(bars[i].height - bars[j].height);
                double score = yDiff + hDiff;
                if (score < minDiff) {
                    minDiff = score;
                    best1 = bars[i];
                    best2 = bars[j];
                }
            }
        }
    }

    // ---------- 可视化 ----------
    Mat resultImg = srcImg.clone();

    // 绘制所有候选灯条（黄色）
    for (const auto& r : bars) {
        rectangle(resultImg, r, Scalar(0, 255, 255), 1);
    }

    // 绘制最佳配对（红+绿+连线）
    if (best1.area() > 0 && best2.area() > 0) {
        rectangle(resultImg, best1, Scalar(0, 0, 255), 2);
        rectangle(resultImg, best2, Scalar(0, 255, 0), 2);
        line(resultImg, (best1.br() + best1.tl()) * 0.5,
                        (best2.br() + best2.tl()) * 0.5,
                        Scalar(255, 0, 0), 2);
    }

    imshow("灯条检测与配对结果", resultImg);
    waitKey(0);
    destroyWindow("灯条检测与配对结果");

    imwrite("../resources/lightbars_pair.png", resultImg);

    return make_pair(best1, best2);
}


// ------------------------- 数字识别 -------------------------
int recognizeDigit(const Mat& src, Rect bar1, Rect bar2, const string& templateDir) {

    cout << "进入 recognizeDigit()" << endl;

    // 计算灯条间的数字 ROI
    int x1 = min(bar1.x + bar1.width, bar2.x + bar2.width);
    int x2 = max(bar1.x, bar2.x);
    int y1 = min(bar1.y, bar2.y) - 30;
    int y2 = max(bar1.y + bar1.height, bar2.y + bar2.height) + 30;

    x1 = max(0, x1);
    y1 = max(0, y1);
    x2 = min(src.cols - 1, x2);
    y2 = min(src.rows - 1, y2);

    if (x2 <= x1 || y2 <= y1) {
        cout << "ROI 无效" << endl;
        return -1;
    }

    Mat roi = src(Rect(Point(x1, y1), Point(x2, y2))).clone();
    cvtColor(roi, roi, COLOR_BGR2GRAY);
    threshold(roi, roi, 0, 255, THRESH_BINARY | THRESH_OTSU);

    // 保存 ROI 图像
    imwrite("debug/roi.png", roi);

    int bestDigit = -1;
    double bestScore = 1e9;

    for (int d = 0; d <= 9; d++) {
        string filename = templateDir + "/" + to_string(d) + ".png";
        Mat tpl = imread(filename, IMREAD_GRAYSCALE);
        if (tpl.empty()) continue;

        // 尺寸调整
        Mat roiResized;
        resize(roi, roiResized, tpl.size());

        // 模板匹配
        Mat result;
        matchTemplate(roiResized, tpl, result, TM_SQDIFF_NORMED);
        double minVal;
        minMaxLoc(result, &minVal, 0, 0, 0);

        cout << "Digit " << d << " score=" << minVal << endl;

        // 保存对比结果
        string savePath = "debug/match_" + to_string(d) + ".png";
        Mat concat;
        hconcat(roiResized, tpl, concat);  // 左边 ROI, 右边模板
        putText(concat, "Score=" + to_string(minVal), Point(5, 20),
                FONT_HERSHEY_SIMPLEX, 0.6, Scalar(128), 2);
        imwrite(savePath, concat);

        if (minVal < bestScore) {
            bestScore = minVal;
            bestDigit = d;
        }
    }

    cout << "识别结果: " << bestDigit << " (bestScore=" << bestScore << ")" << endl;
    return bestDigit;
}



// 1. 灰度图转换（无问题）
void gray(Mat& img) {
    Mat grayImg;
    cvtColor(img, grayImg, COLOR_BGR2GRAY);
    imshow("灰度图", grayImg);
    waitKey(0);
    destroyWindow("灰度图");
    imwrite("../resources/gray.png",grayImg);
}

// 2. HSV转换（函数名小写，避免与变量混淆）
void hsvConvert(Mat& img) {
    Mat hsvImg;
    cvtColor(img, hsvImg, COLOR_BGR2HSV);
    imshow("HSV图片", hsvImg);
    waitKey(0);
    destroyWindow("HSV图片");
    imwrite("../resources/HSV.png",hsvImg);
}

// 3. 均值滤波（重命名为meanBlur，避免与OpenCV内置blur函数冲突）
void meanBlur(Mat& img) {
    Mat blurImg;
    blur(img, blurImg, Size(5, 5)); // 调用OpenCV内置均值滤波函数
    imshow("均值滤波", blurImg);
    waitKey(0);
    destroyWindow("均值滤波");
    imwrite("../resources/meanBlur.png",blurImg);
}

// 4. 高斯滤波（无问题）
void gaussianBlur(Mat& img) {
    Mat gaussianImg;
    GaussianBlur(img, gaussianImg, Size(5, 5), 1.5);
    imshow("高斯滤波", gaussianImg);
    waitKey(0);
    destroyWindow("高斯滤波");
    imwrite("../resources/gaussian.png",gaussianImg);
}

// 5. 提取红色区域（无问题，补全掩码合并逻辑）
void extractRed(Mat& img) {
    Mat hsv, mask, mask1, mask2;
    cvtColor(img, hsv, COLOR_BGR2HSV);
    inRange(hsv, Scalar(0, 100, 100), Scalar(10, 255, 255), mask1); // 红色区间1
    inRange(hsv, Scalar(170, 100, 100), Scalar(180, 255, 255), mask2); // 红色区间2
    bitwise_or(mask1, mask2, mask); // 合并两个红色区间
    imshow("红色区域", mask);
    waitKey(0);
    destroyWindow("红色区域");
    imwrite("../resources/red_region.png",mask);
}

// 6. 红色外轮廓及面积计算（无问题）
void findRedContoursWithArea(Mat& bgrImg) {
    Mat hsvImg;
    cvtColor(bgrImg, hsvImg, COLOR_BGR2HSV);
    Scalar lowerRed1(0, 120, 70);
    Scalar upperRed1(10, 255, 255);
    Scalar lowerRed2(170, 120, 70);
    Scalar upperRed2(180, 255, 255);

    Mat redMask1, redMask2, redMask;
    inRange(hsvImg, lowerRed1, upperRed1, redMask1);
    inRange(hsvImg, lowerRed2, upperRed2, redMask2);
    bitwise_or(redMask1, redMask2, redMask);

    Mat kernel = getStructuringElement(MORPH_ELLIPSE, Size(5, 5));
    erode(redMask, redMask, kernel);
    dilate(redMask, redMask, kernel);

    vector<vector<Point>> contours;
    findContours(redMask, contours, RETR_EXTERNAL, CHAIN_APPROX_SIMPLE);

    Mat resultImg = bgrImg.clone();
    cout << "检测到 " << contours.size() << " 个红色外轮廓，面积如下：" << endl;
    for (size_t i = 0; i < contours.size(); i++) {
        double area = contourArea(contours[i]);
        cout << "轮廓 " << i + 1 << " 面积：" << fixed << setprecision(2) << area << " 像素" << endl;
        Rect boundingRect = cv::boundingRect(contours[i]);
        putText(resultImg, "Area: " + to_string(int(area)), Point(boundingRect.x, boundingRect.y - 10), 
                FONT_HERSHEY_SIMPLEX, 0.5, Scalar(0, 255, 0), 1);
    }

    drawContours(resultImg, contours, -1, Scalar(0, 255, 0), 2);
    imshow("红色外轮廓及面积", resultImg);
    waitKey(0);
    destroyWindow("红色外轮廓及面积");
    imwrite("../resources/red_contours.png",resultImg);
}

// 7. 红色区域Bounding Box（关键修正：语法错误+不修改原始图像）
void drawRedBoundingBox(Mat& img) {
    // 修正拼写：Bouning → Bounding
    Mat hsvImg, resultImg = img.clone(); // 克隆原图，避免修改输入的原始图像
    cvtColor(img, hsvImg, COLOR_BGR2HSV);

    // 修正语法错误：删除upperRed1后的多余分号
    Scalar lowerRed1(0, 120, 70);
    Scalar upperRed1(10, 255, 255); // 原错误：Scalar upperRed1;(10, 255, 255);
    Scalar lowerRed2(170, 120, 70);
    Scalar upperRed2(180, 255, 255);

    Mat redMask1, redMask2, redMask;
    inRange(hsvImg, lowerRed1, upperRed1, redMask1);
    inRange(hsvImg, lowerRed2, upperRed2, redMask2);
    bitwise_or(redMask1, redMask2, redMask);

    Mat kernel = getStructuringElement(MORPH_ELLIPSE, Size(5, 5));
    erode(redMask, redMask, kernel);
    dilate(redMask, redMask, kernel);

    vector<vector<Point>> contours;
    findContours(redMask, contours, RETR_EXTERNAL, CHAIN_APPROX_SIMPLE);

    if (contours.empty()) {
        cout << "未检测到红色区域！" << endl;
    } else {
        cout << "检测到 " << contours.size() << " 个红色目标，已绘制 Bounding Box。" << endl;
        for (size_t i = 0; i < contours.size(); i++) {
            Rect redRect = boundingRect(contours[i]);
            // 在克隆图上绘制，不修改原始img
            rectangle(resultImg, redRect, Scalar(0, 0, 255), 2);
            putText(resultImg, "Red " + to_string(i + 1), Point(redRect.x, redRect.y - 10), 
                    FONT_HERSHEY_SIMPLEX, 0.5, Scalar(0, 0, 255), 1);
        }
        imshow("红色区域 Bounding Box", resultImg);
        waitKey(0);
        destroyWindow("红色区域 Bounding Box");
        imwrite("../resources/red_bounding_box.png",resultImg);
    }
}

// 8. 提取高亮区域+系列处理（无问题，解释宽度翻倍逻辑）
void processHighlightRegion(Mat& img) {
    Mat hsvImg, highlightMask;
    cvtColor(img, hsvImg, COLOR_BGR2HSV);

    // 高亮区域：低饱和（S=0-100）+ 高亮度（V=200-255）
    Scalar lowerHighlight(0, 0, 200);
    Scalar upperHighlight(180, 100, 255);
    inRange(hsvImg, lowerHighlight, upperHighlight, highlightMask);

    // 灰度化（复用单通道掩码）
    Mat grayImg = highlightMask.clone();
    // 二值化
    Mat binaryImg;
    threshold(grayImg, binaryImg, 127, 255, THRESH_BINARY);

    // 膨胀
    Mat kernel = getStructuringElement(MORPH_ELLIPSE, Size(5, 5));
    Mat dilateImg;
    dilate(binaryImg, dilateImg, kernel, Point(-1, -1), 1);
    // 腐蚀
    Mat erodeImg;
    erode(dilateImg, erodeImg, kernel, Point(-1, -1), 1);

    // 漫水处理（双边滤波：保边模糊）
    Mat floodImg;
    bilateralFilter(erodeImg, floodImg, 9, 75, 75);

    imshow("高亮区域处理结果", floodImg);
    waitKey(0);
    destroyWindow("高亮区域处理结果");
    imwrite("../resources/highlight.png",floodImg);
}

// 实现：绘制圆形/方形/文字 + 红色外轮廓 + 红色Bounding Box
void drawMultipleElements(Mat& inputImg, 
                         Point circleCenter = Point(-1, -1),  // 圆形默认圆心（图像中心）
                         int circleRadius = 50,              // 圆形默认半径
                         Point rectTopLeft = Point(100, 100),// 方形默认左上角
                         Size rectSize = Size(150, 100),     // 方形默认宽高
                         string textContent = "Custom Text", // 文字默认内容
                         Point textPos = Point(50, 50))      // 文字默认位置
{
    // 克隆原图作为画布（不修改输入图像）
    Mat canvas = inputImg.clone();

    // 处理圆形默认圆心（未指定则设为图像中心）
    if (circleCenter.x == -1 && circleCenter.y == -1) {
        circleCenter = Point(canvas.cols / 2, canvas.rows / 2);
    }

    // 1. 绘制基础图形
    // 圆形（蓝色，线宽3）
    circle(canvas, circleCenter, circleRadius, Scalar(255, 0, 0), 3);
    // 方形（绿色，线宽2）
    Rect rect(rectTopLeft, rectSize);
    rectangle(canvas, rect, Scalar(0, 255, 0), 2);
    // 文字（黑色，字体大小0.8，线宽1）
    putText(canvas, "wawayu", textPos, FONT_HERSHEY_SIMPLEX, 0.8, Scalar(0, 0, 0), 1);

    // 2. 提取红色区域并绘制轮廓+Bounding Box
    Mat hsvImg, redMask1, redMask2, redMask;
    cvtColor(inputImg, hsvImg, COLOR_BGR2HSV);

    // 红色HSV双区间
    Scalar lowerRed1(0, 120, 70), upperRed1(10, 255, 255);
    Scalar lowerRed2(170, 120, 70), upperRed2(180, 255, 255);

    inRange(hsvImg, lowerRed1, upperRed1, redMask1);
    inRange(hsvImg, lowerRed2, upperRed2, redMask2);
    bitwise_or(redMask1, redMask2, redMask);

    // 形态学去噪
    Mat kernel = getStructuringElement(MORPH_ELLIPSE, Size(5, 5));
    erode(redMask, redMask, kernel);
    dilate(redMask, redMask, kernel);

    // 检测红色外轮廓
    vector<vector<Point>> contours;
    findContours(redMask, contours, RETR_EXTERNAL, CHAIN_APPROX_SIMPLE);

    // 绘制红色特征
    if (contours.empty()) {
        cout << "未检测到红色区域，仅显示基础图形" << endl;
    } else {
        cout << "检测到 " << contours.size() << " 个红色目标，已绘制轮廓和Bounding Box" << endl;
        for (size_t i = 0; i < contours.size(); i++) {
            // 红色外轮廓（线宽2）
            drawContours(canvas, contours, i, Scalar(0, 0, 255), 2);
            // 红色Bounding Box（线宽2）
            Rect redRect = boundingRect(contours[i]);
            rectangle(canvas, redRect, Scalar(0, 0, 255), 2);
            // 标注目标序号（红色文字）
            putText(canvas, "Red " + to_string(i + 1), Point(redRect.x, redRect.y - 10), 
                    FONT_HERSHEY_SIMPLEX, 0.5, Scalar(0, 0, 255), 1);
        }
    }

    // 显示结果
    imshow("图像绘制结果", canvas);
    waitKey(0);
    destroyWindow("图像绘制结果");
    imwrite("../resources/draw.png",canvas);
}

// 处理图像（旋转+裁剪）
void processImage(Mat& inputImg) {
    // 克隆原图，避免修改输入图像的原始数据
    Mat img = inputImg.clone();

    // -------------------------- 1. 图像旋转35度（逆时针，中心旋转）--------------------------
    // 步骤1：确定旋转中心（图像中心，坐标需为浮点数）
    Point2f rotateCenter(img.cols / 2.0, img.rows / 2.0);
    // 步骤2：生成旋转矩阵（角度35度，缩放因子1.0→不缩放）
    // 注：OpenCV中角度为正值时表示“逆时针旋转”，负值为顺时针
    Mat rotationMatrix = getRotationMatrix2D(rotateCenter, 35, 1.0);
    // 步骤3：应用旋转矩阵（输出图像尺寸与原图一致，超出部分填充黑色）
    Mat rotatedImg;
    warpAffine(img, rotatedImg, rotationMatrix, img.size());

    // -------------------------- 2. 图像裁剪（左上角1/4区域）--------------------------
    // 定义左上角1/4的ROI（感兴趣区域）：x=0, y=0（左上角起点），宽=cols/2，高=rows/2
    // 面积 = (cols/2) * (rows/2) = 原图面积的1/4
    Rect topLeftROI(0, 0, img.cols / 2, img.rows / 2);
    // 裁剪ROI区域，得到左上角1/4图像
    Mat croppedImg = img(topLeftROI);

    // -------------------------- 显示处理结果 --------------------------
    // 显示旋转后的图像
    imshow("图像旋转35度（逆时针）", rotatedImg);
    waitKey(0); // 按任意键关闭旋转图像窗口
    destroyWindow("图像旋转35度（逆时针）");
    imwrite("../resources/ratete.png",rotatedImg);

    // 显示裁剪后的图像
    imshow("图像裁剪（左上角1/4）", croppedImg);
    waitKey(0); // 按任意键关闭裁剪图像窗口
    destroyWindow("图像裁剪（左上角1/4）");
    imwrite("../resources/cropped.png",croppedImg);
}

// 识别图片中的灯条装甲板


// 主函数（调用所有功能，顺序执行）
int main() {
    // 读取图像（需确保路径正确，若图像与可执行文件同级，可直接写文件名）
    Mat img = imread("../resources/test_image.png");
    if (img.empty()) {
        cout << "无法读取图像！请检查路径是否正确。" << endl;
        return -1;
    }

    // 显示原图
    imshow("原图", img);
    waitKey(0);
    destroyWindow("原图");

    // 按顺序执行所有图像处理功能
    gray(img);
    hsvConvert(img);
    meanBlur(img);
    gaussianBlur(img);
    extractRed(img);
    findRedContoursWithArea(img);
    drawRedBoundingBox(img);
    processHighlightRegion(img);
    drawMultipleElements(img);
    processImage(img);

    // 第二张图像：灯条检测与数字识别
    Mat img_2 = imread("../resources/test_iamge_2.png"); 
    if (img_2.empty()) {
        cout << "无法读取图像！请检查路径是否正确。" << endl;
        return -1;
    }

    // 显示原图
    imshow("原图2", img_2);
    waitKey(0);
    destroyWindow("原图2");

    // 检测并配对灯条
    auto bestPair = detectAndPairLightBars(img_2);

    cout << "准备进入识别函数" << endl;

    Rect bar1 = bestPair.first;
    Rect bar2 = bestPair.second;

    if (bar1.area() > 0 && bar2.area() > 0) {
        int digit = recognizeDigit(img_2, bar1, bar2, "digits");  
        cout << "最终识别结果: " << digit << endl;
    } else {
        cout << "未找到有效灯条对" << endl;
    }

    waitKey(0);
    return 0;
}




