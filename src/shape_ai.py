import cv2
import numpy as np


def _angle_cos(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray) -> float:
    v1 = p0 - p1
    v2 = p2 - p1
    denom = (np.linalg.norm(v1) * np.linalg.norm(v2)) + 1e-6
    return float(np.dot(v1, v2) / denom)


def _heart_points(cx: float, cy: float, scale: float, num_pts: int = 120) -> np.ndarray:
    t = np.linspace(0, 2 * np.pi, num_pts)
    hx = 16.0 * (np.sin(t) ** 3)
    hy = -(
        13.0 * np.cos(t)
        - 5.0 * np.cos(2 * t)
        - 2.0 * np.cos(3 * t)
        - np.cos(4 * t)
    )
    # Normalize around [-1, 1]
    hx = hx / 16.0
    hy = hy / 17.0
    pts = np.column_stack([cx + hx * scale, cy + hy * scale]).astype(np.int32)
    return pts.reshape(-1, 1, 2)


def _is_heart_like(contour: np.ndarray, x: int, y: int, bw: int, bh: int) -> bool:
    """
    Detects a rough heart shape:
    - Roughly balanced width/height
    - Top middle has an indentation (concavity between two upper lobes)
    - Bottom narrows toward a point
    """
    if bw < 45 or bh < 45:
        return False
    aspect = bw / float(bh + 1e-6)
    if not (0.72 <= aspect <= 1.45):
        return False

    hull = cv2.convexHull(contour, returnPoints=False)
    if hull is None or len(hull) < 4:
        return False

    defects = cv2.convexityDefects(contour, hull)
    if defects is None:
        return False

    # Look for top-region indentation between the two lobes
    top_y_limit = y + int(bh * 0.48)
    mid_x_min = x + int(bw * 0.28)
    mid_x_max = x + int(bw * 0.72)

    has_top_dip = False
    for i in range(defects.shape[0]):
        _, _, far_idx, depth = defects[i, 0]
        depth_px = depth / 256.0
        fx, fy = contour[far_idx][0]
        if fy <= top_y_limit and mid_x_min <= fx <= mid_x_max and depth_px >= max(6.0, bh * 0.06):
            has_top_dip = True
            break

    return has_top_dip


def recognize_and_snap_shape(
    canvas: np.ndarray,
    prev_canvas: np.ndarray | None,
    color: tuple[int, int, int],
    thickness: int = 5,
) -> tuple[np.ndarray, str]:
    h, w, _ = canvas.shape
    out = canvas.copy()

    if prev_canvas is None:
        return out, "Draw a shape first, then press [S]"

    diff = cv2.absdiff(canvas, prev_canvas)
    gray_diff = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray_diff, 15, 255, cv2.THRESH_BINARY)
    thresh = cv2.dilate(thresh, np.ones((7, 7), np.uint8), iterations=1)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return out, "No new stroke found"

    largest = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(largest)
    perimeter = cv2.arcLength(largest, closed=False)

    if area < 350 and perimeter < 70:
        return out, "Stroke too small"

    mask_erase = np.zeros((h, w), dtype=np.uint8)
    cv2.drawContours(mask_erase, [largest], -1, 255, thickness=thickness + 14)
    out[mask_erase > 0] = (0, 0, 0)

    x, y, bw, bh = cv2.boundingRect(largest)
    aspect = bw / float(bh + 1e-6)

    # 1. Straight / Angled Line check
    pts = largest.reshape(-1, 2).astype(np.float32)
    if len(pts) >= 8:
        vx, vy, x0, y0 = cv2.fitLine(pts, cv2.DIST_L2, 0, 0.01, 0.01)
        vec = pts - np.array([x0[0], y0[0]])
        line_dir = np.array([vx[0], vy[0]])
        perp = np.array([-vy[0], vx[0]])
        along = vec @ line_dir
        orth = np.abs(vec @ perp)
        span = float(along.max() - along.min()) + 1e-6
        rms_dev = float(np.sqrt(np.mean(orth**2)))
        if span > 65 and (rms_dev / span) < 0.08:
            p_start = tuple(pts[int(np.argmin(along))].astype(int))
            p_end = tuple(pts[int(np.argmax(along))].astype(int))
            cv2.line(out, p_start, p_end, color, thickness, cv2.LINE_AA)
            return out, "AI Shape: LINE"

    # 2. Heart check
    if _is_heart_like(largest, x, y, bw, bh):
        cx = x + bw / 2.0
        cy = y + bh / 2.0
        scale = min(bw, bh) * 0.52
        h_pts = _heart_points(cx, cy, scale)
        cv2.polylines(out, [h_pts], isClosed=True, color=color, thickness=thickness, lineType=cv2.LINE_AA)
        return out, "AI Shape: HEART"

    hull = cv2.convexHull(largest)
    hull_area = cv2.contourArea(hull) + 1e-6
    solidity = area / hull_area
    circularity = (4.0 * np.pi * area) / ((cv2.arcLength(largest, closed=True) ** 2) + 1e-6)

    peri_closed = cv2.arcLength(hull, closed=True)
    approx = cv2.approxPolyDP(hull, 0.04 * peri_closed, closed=True)

    # 3. Circle check
    if circularity > 0.72 and solidity > 0.85 and 0.72 <= aspect <= 1.38:
        (cx, cy), radius = cv2.minEnclosingCircle(largest)
        cv2.circle(out, (int(cx), int(cy)), int(radius), color, thickness, cv2.LINE_AA)
        return out, "AI Shape: CIRCLE"

    # 4. Triangle check
    if len(approx) == 3 and solidity > 0.78:
        cv2.polylines(out, [approx], isClosed=True, color=color, thickness=thickness, lineType=cv2.LINE_AA)
        return out, "AI Shape: TRIANGLE"

    # 5. Rectangle / Square check
    if len(approx) == 4 and solidity > 0.80:
        max_cos = 0.0
        for i in range(4):
            p0 = approx[(i - 1) % 4][0]
            p1 = approx[i][0]
            p2 = approx[(i + 1) % 4][0]
            max_cos = max(max_cos, abs(_angle_cos(p0, p1, p2)))
        if max_cos < 0.35:
            cv2.rectangle(out, (x, y), (x + bw, y + bh), color, thickness, cv2.LINE_AA)
            label = "AI Shape: SQUARE" if 0.82 <= aspect <= 1.22 else "AI Shape: RECTANGLE"
            return out, label

    # Fallback smooth contour
    cv2.polylines(out, [approx], isClosed=False, color=color, thickness=thickness, lineType=cv2.LINE_AA)
    return out, "AI Sketch: CURVE"