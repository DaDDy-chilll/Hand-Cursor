"""
Dual-Hand Cursor Control v2.1
==============================
LEFT  HAND  ->  Move cursor  (index finger tip)
RIGHT HAND  ->  All mouse actions:
  index + thumb pinch          -> RIGHT click
  middle + thumb pinch         -> LEFT  click
  index slides fwd/back on thumb -> Scroll (forward=up, backward=down)
  hold index+thumb >= 0.8s    -> Drag
Press Q to quit, P to pause.
"""

import cv2
import mediapipe as mp
import pyautogui
import numpy as np
import time
from collections import deque

# ── PyAutoGUI ─────────────────────────────────────────────────────────────────
pyautogui.FAILSAFE = True
pyautogui.PAUSE = 0

# ── MediaPipe ─────────────────────────────────────────────────────────────────
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=2,
    min_detection_confidence=0.75,
    min_tracking_confidence=0.75,
)
mp_draw   = mp.solutions.drawing_utils
mp_styles = mp.solutions.drawing_styles

# ── Screen / Camera ───────────────────────────────────────────────────────────
screen_w, screen_h = pyautogui.size()
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1000)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 780)
cap.set(cv2.CAP_PROP_FPS, 30)

# ── Tuning ────────────────────────────────────────────────────────────────────
SMOOTHING_ALPHA    = 0.18   # EMA alpha: lower=smoother/more-lag, higher=snappier
CAMERA_MARGIN      = 80     # px — dead-zone at frame edges for cursor mapping
PINCH_DIST         = 42     # px — index/middle + thumb distance = pinch
SCROLL_ENGAGE_MAX  = 58     # px — max index-thumb gap to enter scroll mode
SCROLL_DEAD_ZONE   = 5      # px — ignore micro slides
SCROLL_SENSITIVITY = 5      # scroll units per pixel of slide
DRAG_HOLD_SEC      = 0.80   # seconds of index-pinch before drag begins
CLICK_COOLDOWN     = 0.45   # seconds between clicks

# ── State ─────────────────────────────────────────────────────────────────────
smooth_x, smooth_y   = screen_w / 2, screen_h / 2
prev_positions        = deque(maxlen=5)

lh_index_pinch_start  = None
lh_middle_pinch_start = None
last_left_click        = 0.0
last_right_click       = 0.0
is_dragging            = False
scroll_ref_x           = None
paused                 = False


# ── Helpers ───────────────────────────────────────────────────────────────────
def lm_px(lm, w, h):
    return int(lm.x * w), int(lm.y * h)

def dist2d(a, b):
    return np.hypot(a[0]-b[0], a[1]-b[1])

def hand_label(classification):
    # Frame is flipped -> MediaPipe Left/Right is swapped vs user perspective
    raw = classification[0].label
    return "Right" if raw == "Left" else "Left"

def draw_status(frame, text):
    fh, fw = frame.shape[:2]
    cv2.rectangle(frame, (0, fh-42), (fw, fh), (22, 22, 22), -1)
    cv2.putText(frame, text, (10, fh-13),
                cv2.FONT_HERSHEY_SIMPLEX, 0.50, (210,210,210), 1, cv2.LINE_AA)

def draw_badge(frame, text, color=(50,220,255)):
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
    bx = frame.shape[1] - tw - 20
    cv2.rectangle(frame, (bx-8, 8), (frame.shape[1]-6, th+20), (30,30,30), -1)
    cv2.putText(frame, text, (bx, th+14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2, cv2.LINE_AA)

def draw_popup(frame, text, color=(0,230,100)):
    cx, cy = frame.shape[1]//2, frame.shape[0]//3
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, 1.0, 2)
    ox = cx - tw//2
    cv2.putText(frame, text, (ox, cy), cv2.FONT_HERSHEY_DUPLEX,
                1.0, (0,0,0), 5, cv2.LINE_AA)
    cv2.putText(frame, text, (ox, cy), cv2.FONT_HERSHEY_DUPLEX,
                1.0, color, 2, cv2.LINE_AA)


# ── Legend data ───────────────────────────────────────────────────────────────
LEGEND = [
    ("LEFT:  index tip = move cursor",           (0, 180, 255)),
    ("RIGHT: index+thumb pinch = right click",   (0, 255,  80)),
    ("RIGHT: middle+thumb pinch = left click",   (0, 150, 255)),
    ("RIGHT: index slides on thumb = scroll",    (0, 200, 255)),
    ("RIGHT: hold index+thumb 0.8s = drag",      (255, 80, 200)),
]


# ── Main loop ─────────────────────────────────────────────────────────────────
print("Dual-Hand Cursor Control started. Q = quit, P = pause.")

while cap.isOpened():
    ok, frame = cap.read()
    if not ok:
        continue

    frame = cv2.flip(frame, 1)
    fh, fw = frame.shape[:2]
    now = time.time()

    # Pause screen
    if paused:
        draw_popup(frame, "PAUSED  (P to resume)", (255,165,0))
        draw_status(frame, "PAUSED")
        cv2.imshow("Dual-Hand Cursor Controller", frame)
        k = cv2.waitKey(1) & 0xFF
        if k == ord("p"): paused = False
        elif k == ord("q"): break
        continue

    # MediaPipe
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    rgb.flags.writeable = False
    results = hands.process(rgb)
    rgb.flags.writeable = True

    # Active zone rectangle
    cv2.rectangle(frame,
                  (CAMERA_MARGIN, CAMERA_MARGIN),
                  (fw-CAMERA_MARGIN, fh-CAMERA_MARGIN),
                  (65,65,65), 1)

    status_parts  = []
    gesture_label = ""
    gesture_color = (50, 220, 255)
    popup_text    = ""
    popup_color   = (0, 230, 100)

    if results.multi_hand_landmarks:
        for idx, hand_lms in enumerate(results.multi_hand_landmarks):

            label = hand_label(results.multi_handedness[idx].classification)

            # Draw landmarks
            mp_draw.draw_landmarks(
                frame, hand_lms, mp_hands.HAND_CONNECTIONS,
                mp_styles.get_default_hand_landmarks_style(),
                mp_styles.get_default_hand_connections_style(),
            )

            # Hand label near wrist
            wrist = lm_px(hand_lms.landmark[0], fw, fh)
            badge_col = (0,180,255) if label == "Left" else (0,255,150)
            cv2.putText(frame, label, (wrist[0]-20, wrist[1]+22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, badge_col, 2, cv2.LINE_AA)

            # Key landmarks
            thumb_tip  = lm_px(hand_lms.landmark[4],  fw, fh)
            index_tip  = lm_px(hand_lms.landmark[8],  fw, fh)
            middle_tip = lm_px(hand_lms.landmark[12], fw, fh)

            # ══════════════════════════════════════════════════════════════
            # RIGHT HAND — cursor movement
            # ══════════════════════════════════════════════════════════════
            if label == "Left":
                raw_x, raw_y = index_tip
                tx = np.interp(raw_x, (CAMERA_MARGIN, fw-CAMERA_MARGIN),
                               (0, screen_w))
                ty = np.interp(raw_y, (CAMERA_MARGIN, fh-CAMERA_MARGIN),
                               (0, screen_h))
                tx = float(np.clip(tx, 0, screen_w-1))
                ty = float(np.clip(ty, 0, screen_h-1))

                # EMA smoothing
                smooth_x += SMOOTHING_ALPHA * (tx - smooth_x)
                smooth_y += SMOOTHING_ALPHA * (ty - smooth_y)

                # Velocity prediction
                prev_positions.append((smooth_x, smooth_y))
                if len(prev_positions) >= 2:
                    vx = smooth_x - prev_positions[-2][0]
                    vy = smooth_y - prev_positions[-2][1]
                    px, py = smooth_x + vx*0.5, smooth_y + vy*0.5
                else:
                    px, py = smooth_x, smooth_y

                fx = int(np.clip(px, 0, screen_w-1))
                fy = int(np.clip(py, 0, screen_h-1))
                pyautogui.moveTo(fx, fy)

                # Visual — blue dot on index tip
                cv2.circle(frame, index_tip, 11, (0,180,255), -1)
                cv2.circle(frame, index_tip, 11, (255,255,255), 2)
                status_parts.append(f"L: cursor ({fx},{fy})")

            # ══════════════════════════════════════════════════════════════
            # LEFT HAND — mouse actions
            # ══════════════════════════════════════════════════════════════
            elif label == "Right":
                d_idx_thumb = dist2d(index_tip,  thumb_tip)
                d_mid_thumb = dist2d(middle_tip, thumb_tip)

                # Draw distance lines
                cv2.line(frame, index_tip,  thumb_tip,
                         (0,255,80)  if d_idx_thumb < PINCH_DIST else (120,120,120), 2)
                cv2.line(frame, middle_tip, thumb_tip,
                         (0,150,255) if d_mid_thumb < PINCH_DIST else (120,120,120), 2)

                # ── 1. SCROLL — index near thumb but not full pinch, slides ─
                in_scroll_zone = (PINCH_DIST * 0.55 < d_idx_thumb < SCROLL_ENGAGE_MAX
                                  and d_mid_thumb > PINCH_DIST)

                if in_scroll_zone:
                    if scroll_ref_x is None:
                        scroll_ref_x = index_tip[0]
                    else:
                        slide = index_tip[0] - scroll_ref_x
                        # forward (finger moves away from wrist) = scroll up
                        if abs(slide) > SCROLL_DEAD_ZONE:
                            scroll_amt = int(-slide / max(1, fw/400) * SCROLL_SENSITIVITY)
                            if scroll_amt != 0:
                                pyautogui.scroll(scroll_amt)
                            scroll_ref_x = index_tip[0]

                    mid_pt = ((index_tip[0]+thumb_tip[0])//2,
                              (index_tip[1]+thumb_tip[1])//2)
                    cv2.circle(frame, mid_pt, 15, (255,200,0), 2)
                    gesture_label = "SCROLL"
                    gesture_color = (0, 200, 255)
                    status_parts.append("R: scroll")

                else:
                    scroll_ref_x = None

                    # ── 2. LEFT CLICK — middle + thumb ───────────────────
                    if d_mid_thumb < PINCH_DIST:
                        if lh_middle_pinch_start is None:
                            lh_middle_pinch_start = now
                        cv2.circle(frame, middle_tip, 14, (0,150,255), 3)
                        gesture_label = "LEFT CLICK ●"
                        gesture_color = (0,150,255)
                    else:
                        if (lh_middle_pinch_start is not None
                                and now - lh_middle_pinch_start > 0.05
                                and now - last_left_click > CLICK_COOLDOWN):
                            pyautogui.click()
                            last_left_click = now
                            popup_text  = "LEFT CLICK ●"
                            popup_color = (0, 150, 255)
                        lh_middle_pinch_start = None

                    # ── 3. RIGHT CLICK / DRAG — index + thumb ─────────────
                    if d_idx_thumb < PINCH_DIST:
                        if lh_index_pinch_start is None:
                            lh_index_pinch_start = now
                        hold = now - lh_index_pinch_start

                        if hold >= DRAG_HOLD_SEC:
                            if not is_dragging:
                                pyautogui.mouseDown()
                                is_dragging = True
                            gesture_label = "DRAG"
                            gesture_color = (255, 80, 200)
                            status_parts.append("R: drag")

                        cv2.circle(frame, index_tip, 14, (0,255,80), 3)
                    else:
                        if lh_index_pinch_start is not None:
                            hold = now - lh_index_pinch_start
                            if is_dragging:
                                pyautogui.mouseUp()
                                is_dragging = False
                                gesture_label = "DROP"
                            elif (hold > 0.05
                                  and now - last_right_click > CLICK_COOLDOWN):
                                pyautogui.rightClick()
                                last_right_click = now
                                popup_text  = "RIGHT CLICK ▶"
                                popup_color = (0, 255, 80)
                                gesture_label = "RIGHT CLICK ▶"
                                gesture_color = (0, 255, 80)
                            lh_index_pinch_start = None

                        if not gesture_label:
                            status_parts.append("R: ready")

    # ── Draw overlays ─────────────────────────────────────────────────────────
    if popup_text:
        draw_popup(frame, popup_text, popup_color)
    if gesture_label:
        draw_badge(frame, gesture_label, gesture_color)

    # Legend
    for i, (txt, col) in enumerate(LEGEND):
        cv2.putText(frame, txt, (8, 20+i*18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.37, (0,0,0), 3, cv2.LINE_AA)
        cv2.putText(frame, txt, (8, 20+i*18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.37, col,   1, cv2.LINE_AA)

    if not results.multi_hand_landmarks:
        status_parts = ["No hands detected — show hands to camera"]

    draw_status(frame, "  |  ".join(status_parts) if status_parts
                else "[Q] Quit  [P] Pause")

    cv2.imshow("Dual-Hand Cursor Controller", frame)

    k = cv2.waitKey(1) & 0xFF
    if k == ord("q"):
        break
    elif k == ord("p"):
        paused = True
        if is_dragging:
            pyautogui.mouseUp()
            is_dragging = False

# ── Cleanup ───────────────────────────────────────────────────────────────────
if is_dragging:
    pyautogui.mouseUp()
cap.release()
cv2.destroyAllWindows()
print("Dual-Hand Cursor Control stopped.")