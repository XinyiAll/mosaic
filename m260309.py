import cv2
import numpy as np


def detect_and_match(img1, img2):

    orb = cv2.ORB_create(6000)

    kp1, des1 = orb.detectAndCompute(img1, None)
    kp2, des2 = orb.detectAndCompute(img2, None)

    bf = cv2.BFMatcher(cv2.NORM_HAMMING)

    matches = bf.knnMatch(des1, des2, k=2)

    good = []
    for m, n in matches:
        if m.distance < 0.75 * n.distance:
            good.append(m)

    pts1 = np.float32([kp1[m.queryIdx].pt for m in good])
    pts2 = np.float32([kp2[m.trainIdx].pt for m in good])

    return pts1, pts2


def compute_piecewise_homography(pts1, pts2, height, strips=10):

    H_list = []
    step = height // strips

    for i in range(strips):

        y1 = i * step
        y2 = (i + 1) * step

        idx = np.where((pts1[:,1] >= y1) & (pts1[:,1] < y2))[0]

        if len(idx) < 8:
            H_list.append(None)
            continue

        p1 = pts1[idx]
        p2 = pts2[idx]

        H, _ = cv2.findHomography(p2, p1, cv2.RANSAC, 5)

        H_list.append(H)

    return H_list


def warp_piecewise(img2, H_list, canvas_w):

    h, w = img2.shape[:2]

    block = 15000
    result = np.zeros((h, canvas_w, 3), dtype=np.uint8)

    for y in range(0, h, block):

        y2 = min(h, y + block)

        sub = img2[y:y2]

        H = H_list[len(H_list)//2]   # 用中间homography

        warped = cv2.warpPerspective(
            sub,
            H,
            (canvas_w, y2-y)
        )

        result[y:y2] = warped

    return result

def stitch(img1, img2):

    h1, w1 = img1.shape[:2]
    h2, w2 = img2.shape[:2]

    h = min(h1, h2)

    img1 = img1[:h, :]
    img2 = img2[:h, :]

    overlap = int(w1 * 0.3)

    roi1 = img1[:, w1-overlap:]
    roi2 = img2[:, :overlap]

    pts1, pts2 = detect_and_match(roi1, roi2)

    pts1[:,0] += w1 - overlap

    H_list = compute_piecewise_homography(pts1, pts2, h, strips=12)

    canvas_w = w1 + w2

    warped2 = warp_piecewise(img2, H_list, canvas_w)

    canvas = np.zeros((h, canvas_w, 3), dtype=np.uint8)

    canvas[:, :w1] = img1

    mask = np.any(warped2 > 0, axis=2)

    canvas[mask] = warped2[mask]

    return canvas


if __name__ == "__main__":

    img1 = cv2.imread(r"C:\xjy\mosaic\data\2021-12-21rkzs\4002_211221_104132_00022_01_005_0088_036_070200.tif")
    img2 = cv2.imread(r"C:\xjy\mosaic\data\2021-12-21rkzs\4002_211221_104135_00023_01_005_0088_036_070200.tif")

    result = stitch(img2, img1)

    cv2.imwrite(r"C:\xjy\mosaic\out\m260309-4.tif", result)
