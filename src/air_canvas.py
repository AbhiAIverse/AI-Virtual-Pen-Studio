import os
from datetime import datetime
import cv2
import mediapipe as mp
import numpy as np

from shape_ai import recognize_and_snap_shape


def is_finger_up(hand_landmarks, tip_id: int, pip_id: int) -> bool:
    return hand_landmarks.landmark[tip_id].y < hand_landmarks.landmark[pip_id].y


def draw_glass_rect(
    img: np.ndarray,
    pt1: tuple[int, int],
    pt2: tuple[int, int],
    bg_color: tuple[int, int, int],
    alpha: float = 0.75,
    border_color: tuple[int, int, int] | None = None,
    thickness: int = 2,
) -> None:
    overlay = img.copy()
    cv2.rectangle(overlay, pt1, pt2, bg_color, -1)
    cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)
    if border_color is not None:
        cv2.rectangle(img, pt1, pt2, border_color, thickness)


def draw_pro_ui(
    frame: np.ndarray,
    active_mode: str,
    active_color: tuple[int, int, int],
    eraser_on: bool,
    undo_count: int,
    brush_size: int,
    board_mode: int,
    status_msg: str,
    hand_detected: bool,
) -> None:
    h, w, _ = frame.shape
    bar_h = 68

    draw_glass_rect(frame, (0, 0), (w, bar_h), (16, 19, 26), alpha=0.86)
    cv2.line(frame, (0, bar_h), (w, bar_h), (70, 80, 98), 1)

    buttons = [
        ("CLEAR", 12, 90, (38, 43, 54), (245, 248, 255), 0.52),
        (f"UN({undo_count})", 96, 170, (38, 43, 54), (245, 248, 255), 0.46),
        ("SNAP", 176, 244, (45, 95, 145), (245, 248, 255), 0.52),
        ("SAVE", 250, 316, (38, 43, 54), (245, 248, 255), 0.52),
        ("ERS", 322, 384, (210, 80, 60) if eraser_on else (38, 43, 54), (245, 248, 255), 0.52),
    ]

    for label, x1, x2, fill, txt_col, scale in buttons:
        y1, y2 = 14, 54
        border = (120, 220, 255) if (label == "ERS" and eraser_on) or (label == "SNAP") else (75, 84, 102)
        draw_glass_rect(frame, (x1, y1), (x2, y2), fill, alpha=0.92, border_color=border, thickness=2)
        ts, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
        cv2.putText(
            frame,
            label,
            (x1 + (x2 - x1 - ts[0]) // 2, y1 + (y2 - y1 + ts[1]) // 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            txt_col,
            2,
            cv2.LINE_AA,
        )

    swatches = [
        ("YEL", 396, 452, (0, 235, 255), (15, 15, 15)),
        ("BLU", 458, 514, (255, 140, 20), (255, 255, 255)),
        ("GRN", 520, 576, (60, 225, 90), (15, 15, 15)),
        ("RED", 582, 638, (65, 65, 245), (255, 255, 255)),
    ]
    for label, x1, x2, bgr, txt_col in swatches:
        y1, y2 = 14, 54
        cv2.rectangle(frame, (x1, y1), (x2, y2), bgr, -1)
        if (not eraser_on) and (bgr == active_color):
            cv2.rectangle(frame, (x1 - 3, y1 - 3), (x2 + 3, y2 + 3), (255, 255, 255), 2)
        ts, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.50, 2)
        cv2.putText(
            frame,
            label,
            (x1 + (x2 - x1 - ts[0]) // 2, y1 + (y2 - y1 + ts[1]) // 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            txt_col,
            2,
            cv2.LINE_AA,
        )

    # Bottom status pill
    board_names = {0: "CAM", 1: "DARK", 2: "WHITE"}
    pill_w, pill_h = 345, 34
    px1, py1 = 14, h - pill_h - 14
    px2, py2 = px1 + pill_w, py1 + pill_h
    mode_accent = (
        (0, 225, 255)
        if active_mode == "DRAW"
        else (255, 140, 60)
        if active_mode == "ERASE"
        else (140, 230, 140)
    )
    draw_glass_rect(frame, (px1, py1), (px2, py2), (16, 19, 26), alpha=0.86, border_color=mode_accent, thickness=2)
    cv2.circle(frame, (px1 + 16, py1 + pill_h // 2), 6, mode_accent, -1)
    cv2.putText(
        frame,
        f"MODE: {active_mode} | PEN:{brush_size}px | {board_names.get(board_mode, 'CAM')}",
        (px1 + 30, py1 + 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (245, 248, 255),
        2,
        cv2.LINE_AA,
    )

    shortcut_hint = "[S] Snap  [B] Board  [+/-] Size  [F] Fullscreen"
    shs, _ = cv2.getTextSize(shortcut_hint, cv2.FONT_HERSHEY_SIMPLEX, 0.46, 2)
    sx1 = max(14, w - shs[0] - 28)
    sy1 = 84
    draw_glass_rect(frame, (sx1 - 8, sy1 - 6), (w - 14, sy1 + 22), (24, 29, 38), alpha=0.82)
    cv2.putText(
        frame, shortcut_hint, (sx1, sy1 + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (215, 225, 240), 2, cv2.LINE_AA
    )

    if not hand_detected:
        hint = "Show hand: 1 index finger = draw | 2 fingers = select"
        hs, _ = cv2.getTextSize(hint, cv2.FONT_HERSHEY_SIMPLEX, 0.50, 2)
        hx1 = max(14, w - hs[0] - 28)
        hy1 = h - 46
        draw_glass_rect(frame, (hx1 - 8, hy1 - 6), (w - 14, hy1 + 24), (90, 55, 20), alpha=0.86)
        cv2.putText(
            frame, hint, (hx1, hy1 + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 240, 190), 2, cv2.LINE_AA
        )

    if status_msg:
        ms, _ = cv2.getTextSize(status_msg, cv2.FONT_HERSHEY_SIMPLEX, 0.56, 2)
        mx1 = max(14, w - ms[0] - 28)
        my1 = 118
        draw_glass_rect(frame, (mx1 - 10, my1 - 6), (w - 14, my1 + 24), (25, 95, 55), alpha=0.92)
        cv2.putText(
            frame, status_msg, (mx1, my1 + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 255), 2, cv2.LINE_AA
        )


def main() -> None:
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Webcam open zhala nahi. Camera index (0/1) check kara.")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    win_name = "AI Virtual Pen Studio"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    is_fullscreen = True
    cv2.setWindowProperty(win_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        model_complexity=0,
        min_detection_confidence=0.45,
        min_tracking_confidence=0.35,
    )
    mp_draw = mp.solutions.drawing_utils

    canvas: np.ndarray | None = None
    last_snapshot_before_stroke: np.ndarray | None = None
    undo_stack: list[np.ndarray] = []
    max_undo = 20

    smooth_x: float | None = None
    smooth_y: float | None = None
    prev_x: int | None = None
    prev_y: int | None = None
    missing_frames = 0
    max_bridge_frames = 5

    alpha_smooth = 0.52
    draw_color = (0, 235, 255)
    brush_size = 7
    eraser_size = 42
    eraser_on = False
    board_mode = 0  # 0 = Camera, 1 = Dark Board, 2 = White Board

    stroke_active = False
    status_msg = ""
    status_timer = 0
    last_click_frame = -15
    frame_idx = 0

    os.makedirs("captures", exist_ok=True)

    def push_undo(curr_canvas: np.ndarray) -> None:
        undo_stack.append(curr_canvas.copy())
        if len(undo_stack) > max_undo:
            undo_stack.pop(0)

    def compose_display(base_img: np.ndarray, draw_canvas: np.ndarray) -> np.ndarray:
        h_i, w_i, _ = base_img.shape
        if board_mode == 1:
            bg = np.full((h_i, w_i, 3), (18, 22, 30), dtype=np.uint8)
        elif board_mode == 2:
            bg = np.full((h_i, w_i, 3), (246, 248, 252), dtype=np.uint8)
        else:
            bg = base_img.copy()

        gray_c = cv2.cvtColor(draw_canvas, cv2.COLOR_BGR2GRAY)
        _, inv_m = cv2.threshold(gray_c, 10, 255, cv2.THRESH_BINARY_INV)
        inv_3ch = cv2.cvtColor(inv_m, cv2.COLOR_GRAY2BGR)
        merged = cv2.bitwise_and(bg, inv_3ch)
        return cv2.bitwise_or(merged, draw_canvas)

    def trigger_snap() -> None:
        nonlocal canvas, status_msg, status_timer
        if canvas is None:
            return
        push_undo(canvas)
        canvas, msg = recognize_and_snap_shape(
            canvas, last_snapshot_before_stroke, draw_color, thickness=max(3, brush_size - 1)
        )
        status_msg = msg
        status_timer = 45

    def trigger_save(curr_frame: np.ndarray) -> None:
        nonlocal status_msg, status_timer
        if canvas is None:
            return
        out_img = compose_display(curr_frame, canvas)
        fname = os.path.join("captures", f"air_pen_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png")
        cv2.imwrite(fname, out_img)
        status_msg = f"Saved: {os.path.basename(fname)}"
        status_timer = 45

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx += 1
        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape

        if canvas is None:
            canvas = np.zeros((h, w, 3), dtype=np.uint8)

        active_mode = "SELECT"
        hand_detected = False

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        results = hands.process(rgb)

        if results.multi_hand_landmarks:
            hand_detected = True
            missing_frames = 0
            hand_lms = results.multi_hand_landmarks[0]
            mp_draw.draw_landmarks(
                frame,
                hand_lms,
                mp_hands.HAND_CONNECTIONS,
                mp_draw.DrawingSpec(color=(0, 255, 200), thickness=2, circle_radius=3),
                mp_draw.DrawingSpec(color=(255, 255, 255), thickness=2),
            )

            index_up = is_finger_up(hand_lms, 8, 6)
            middle_up = is_finger_up(hand_lms, 12, 10)

            raw_x = hand_lms.landmark[8].x * w
            raw_y = hand_lms.landmark[8].y * h

            if smooth_x is None or smooth_y is None:
                smooth_x, smooth_y = raw_x, raw_y
            else:
                smooth_x = alpha_smooth * raw_x + (1.0 - alpha_smooth) * smooth_x
                smooth_y = alpha_smooth * raw_y + (1.0 - alpha_smooth) * smooth_y

            ix, iy = int(smooth_x), int(smooth_y)

            if index_up and middle_up:
                active_mode = "SELECT"
                prev_x, prev_y = None, None
                stroke_active = False
                cv2.circle(frame, (ix, iy), 15, (255, 255, 255), 2)

                if iy <= 68 and (frame_idx - last_click_frame) > 10:
                    if 12 <= ix <= 90:
                        push_undo(canvas)
                        canvas = np.zeros((h, w, 3), dtype=np.uint8)
                        last_snapshot_before_stroke = None
                        status_msg = "Canvas Cleared"
                        status_timer = 30
                        last_click_frame = frame_idx
                    elif 96 <= ix <= 170 and undo_stack:
                        canvas = undo_stack.pop()
                        status_msg = "Undo Applied"
                        status_timer = 30
                        last_click_frame = frame_idx
                    elif 176 <= ix <= 244:
                        trigger_snap()
                        last_click_frame = frame_idx
                    elif 250 <= ix <= 316:
                        trigger_save(frame)
                        last_click_frame = frame_idx
                    elif 322 <= ix <= 384:
                        eraser_on = not eraser_on
                        status_msg = "Eraser ON" if eraser_on else "Pen ON"
                        status_timer = 30
                        last_click_frame = frame_idx
                    elif 396 <= ix <= 452:
                        eraser_on = False
                        draw_color = (0, 235, 255)
                        last_click_frame = frame_idx
                    elif 458 <= ix <= 514:
                        eraser_on = False
                        draw_color = (255, 140, 20)
                        last_click_frame = frame_idx
                    elif 520 <= ix <= 576:
                        eraser_on = False
                        draw_color = (60, 225, 90)
                        last_click_frame = frame_idx
                    elif 582 <= ix <= 638:
                        eraser_on = False
                        draw_color = (65, 65, 245)
                        last_click_frame = frame_idx

            elif index_up and not middle_up and iy > 70:
                if not stroke_active:
                    last_snapshot_before_stroke = canvas.copy()
                    push_undo(canvas)
                    stroke_active = True

                if eraser_on:
                    active_mode = "ERASE"
                    cv2.circle(frame, (ix, iy), eraser_size // 2, (230, 230, 230), 2)
                    if prev_x is not None and prev_y is not None:
                        cv2.line(canvas, (prev_x, prev_y), (ix, iy), (0, 0, 0), eraser_size)
                else:
                    active_mode = "DRAW"
                    cv2.circle(frame, (ix, iy), max(5, brush_size + 2), draw_color, -1)
                    cv2.circle(frame, (ix, iy), max(9, brush_size + 6), (255, 255, 255), 1)
                    if prev_x is not None and prev_y is not None:
                        cv2.line(canvas, (prev_x, prev_y), (ix, iy), draw_color, brush_size, cv2.LINE_AA)

                prev_x, prev_y = ix, iy
            else:
                prev_x, prev_y = None, None
                stroke_active = False
        else:
            missing_frames += 1
            stroke_active = False
            if missing_frames > max_bridge_frames:
                prev_x, prev_y = None, None
                smooth_x, smooth_y = None, None

        if status_timer > 0:
            status_timer -= 1
            if status_timer == 0:
                status_msg = ""

        display_frame = compose_display(frame, canvas)
        draw_pro_ui(
            display_frame,
            active_mode,
            draw_color,
            eraser_on,
            len(undo_stack),
            brush_size,
            board_mode,
            status_msg,
            hand_detected,
        )

        cv2.imshow(win_name, display_frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("s"):
            trigger_snap()
        elif key == ord("b"):
            board_mode = (board_mode + 1) % 3
            labels = {0: "Camera Feed", 1: "Dark Board", 2: "White Board"}
            status_msg = f"Board: {labels[board_mode]}"
            status_timer = 35
        elif key in (ord("+"), ord("=")):
            brush_size = min(24, brush_size + 2)
            status_msg = f"Brush Size: {brush_size}px"
            status_timer = 25
        elif key == ord("-"):
            brush_size = max(2, brush_size - 2)
            status_msg = f"Brush Size: {brush_size}px"
            status_timer = 25
        elif key == ord("f"):
            is_fullscreen = not is_fullscreen
            prop_val = cv2.WINDOW_FULLSCREEN if is_fullscreen else cv2.WINDOW_NORMAL
            cv2.setWindowProperty(win_name, cv2.WND_PROP_FULLSCREEN, prop_val)
        elif key == ord("z") and undo_stack:
            canvas = undo_stack.pop()
        elif key == ord("c"):
            push_undo(canvas)
            canvas = np.zeros((h, w, 3), dtype=np.uint8)

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()