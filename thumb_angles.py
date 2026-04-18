import cv2
import mediapipe as mp
import numpy as np
import math

mp_hands   = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

WRIST, CMC, MCP, IP, TIP = 0, 1, 2, 3, 4

# ── Target angles for ghost overlay ───────────────────────────────
TARGET_CMC = 155
TARGET_MCP = 170
TARGET_IP  = 150

# ── Colors ────────────────────────────────────────────────────────
LINK_COLORS = {
    "cmc": (0,   165, 255),   # orange
    "mcp": (0,   200,  80),   # green
    "ip":  (0,   220, 220),   # yellow-cyan  (replaced old blue-ish)
    "tip": (180,   0, 255),   # purple
}
JOINT_COLORS = {
    WRIST: (180, 180, 180),
    CMC:   (0,   165, 255),
    MCP:   (0,   200,  80),
    IP:    (0,   220, 220),
    TIP:   (180,   0, 255),
}

# ── Angle computation ──────────────────────────────────────────────
def compute_angle(A, B, C):
    v1 = np.array([A[0] - B[0], A[1] - B[1]], dtype=float)
    v2 = np.array([C[0] - B[0], C[1] - B[1]], dtype=float)
    cos_a = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-6)
    return int(np.degrees(np.arccos(np.clip(cos_a, -1.0, 1.0))))

def compute_length(A, B):
    return int(np.linalg.norm(np.array(A, dtype=float) - np.array(B, dtype=float)))

def px(lm, w, h):
    return (int(lm.x * w), int(lm.y * h))

# ── Drawing helpers ────────────────────────────────────────────────
def draw_link(frame, p1, p2, color):
    cv2.line(frame, p1, p2, color, 4, cv2.LINE_AA)

def draw_midpoint_label(frame, p1, p2, text, color):
    mx = (p1[0] + p2[0]) // 2 + 10
    my = (p1[1] + p2[1]) // 2
    cv2.putText(frame, text, (mx, my),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)

def draw_joint(frame, pt, color, label=None, angle=None):
    cv2.circle(frame, pt, 10, color, -1)
    cv2.circle(frame, pt, 10, (255, 255, 255), 2)
    if label:
        cv2.putText(frame, label, (pt[0] - 18, pt[1] - 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    if angle is not None:
        cv2.putText(frame, f"{angle}deg", (pt[0] - 26, pt[1] - 32),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)

# ── Bigger HUD ─────────────────────────────────────────────────────
def draw_hud(frame, cmc_a, mcp_a, ip_a, l1, l2, l3):
    FS     = 0.75   # font scale (was 0.5)
    FT     = 2
    PAD    = 20
    LINE_H = 34

    overlay = frame.copy()
    cv2.rectangle(overlay, (10, 10), (320, 240), (30, 30, 30), -1)
    cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)

    cv2.putText(frame, "-- Angles --", (PAD, 42),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1, cv2.LINE_AA)

    angle_rows = [
        ("CMC", cmc_a, JOINT_COLORS[CMC]),
        ("MCP", mcp_a, JOINT_COLORS[MCP]),
        ("IP",  ip_a,  JOINT_COLORS[IP]),
    ]
    for i, (name, val, color) in enumerate(angle_rows):
        y = 42 + (i + 1) * LINE_H
        cv2.putText(frame, f"{name} angle : {val:>3} deg", (PAD, y),
                    cv2.FONT_HERSHEY_SIMPLEX, FS, color, FT, cv2.LINE_AA)

    cv2.putText(frame, "-- Link lengths (px) --", (PAD, 42 + 4 * LINE_H + 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1, cv2.LINE_AA)

    length_rows = [
        ("CMC-MCP", l1, LINK_COLORS["cmc"]),
        ("MCP-IP",  l2, LINK_COLORS["mcp"]),
        ("IP-Tip",  l3, LINK_COLORS["ip"]),
    ]
    for i, (name, val, color) in enumerate(length_rows):
        y = 42 + (5 + i) * LINE_H + 6
        cv2.putText(frame, f"{name} : {val:>3} px", (PAD, y),
                    cv2.FONT_HERSHEY_SIMPLEX, FS, color, FT, cv2.LINE_AA)

# ── Ghost overlay: 4-link stick (Wrist→CMC→MCP→IP→Tip) ───────────
def build_ghost_points(l0, l1, l2, l3, wrist_origin, cmc_deg, mcp_deg, ip_deg):
    """
    Build ghost joint positions for the full chain Wrist→CMC→MCP→IP→Tip.
    The Wrist→CMC link starts pointing straight up.
    Each joint bends by (180 - interior_angle) to the right.
    Returns [Wrist, CMC, MCP, IP, Tip].
    """
    def turn(deg):
        return math.pi - math.radians(deg)

    dir_angle = -math.pi / 2 + math.radians(45)   # 45 deg clockwise from straight up

    pts = [wrist_origin]

    # Wrist -> CMC (link 0)
    cmc_pt = (
        int(wrist_origin[0] + l0 * math.cos(dir_angle)),
        int(wrist_origin[1] + l0 * math.sin(dir_angle)),
    )
    pts.append(cmc_pt)

    # Bend at CMC
    dir_angle += turn(cmc_deg)

    # CMC -> MCP (link 1)
    mcp_pt = (
        int(cmc_pt[0] + l1 * math.cos(dir_angle)),
        int(cmc_pt[1] + l1 * math.sin(dir_angle)),
    )
    pts.append(mcp_pt)

    # Bend at MCP
    dir_angle += turn(mcp_deg)

    # MCP -> IP (link 2)
    ip_pt = (
        int(mcp_pt[0] + l2 * math.cos(dir_angle)),
        int(mcp_pt[1] + l2 * math.sin(dir_angle)),
    )
    pts.append(ip_pt)

    # Bend at IP
    dir_angle += turn(ip_deg)

    # IP -> Tip (link 3)
    tip_pt = (
        int(ip_pt[0] + l3 * math.cos(dir_angle)),
        int(ip_pt[1] + l3 * math.sin(dir_angle)),
    )
    pts.append(tip_pt)

    return pts   # [Wrist, CMC, MCP, IP, Tip]

def draw_ghost(frame, l0, l1, l2, l3, frame_w, frame_h):
    ALPHA = 0.55
    GHOST_LINK_COLORS = [
        (180, 180, 180),   # Wrist-CMC  grey
        (0,   100, 200),   # CMC-MCP    soft orange-blue
        (40,  160,  60),   # MCP-IP     soft green
        (40,  180, 180),   # IP-Tip     soft cyan
    ]
    GHOST_JOINT_COLOR = (170, 170, 255)

    # Place Wrist anchor at screen centre
    total_h = l0 + l1 + l2 + l3
    wrist_x = frame_w // 2
    wrist_y = frame_h // 2 + total_h // 2
    wrist_origin = (wrist_x, wrist_y)

    pts = build_ghost_points(l0, l1, l2, l3, wrist_origin,
                             TARGET_CMC, TARGET_MCP, TARGET_IP)

    overlay = frame.copy()

    # Semi-transparent background box
    all_x = [p[0] for p in pts]
    all_y = [p[1] for p in pts]
    bx1 = min(all_x) - 25
    by1 = min(all_y) - 35
    bx2 = max(all_x) + 80
    by2 = max(all_y) + 40
    cv2.rectangle(overlay, (bx1, by1), (bx2, by2), (20, 20, 20), -1)

    # Links
    for i in range(4):
        cv2.line(overlay, pts[i], pts[i + 1], GHOST_LINK_COLORS[i], 5, cv2.LINE_AA)

    # Joints + labels
    joint_labels = ["Wrist", "CMC", "MCP", "IP", "Tip"]
    for i, pt in enumerate(pts):
        cv2.circle(overlay, pt, 8, GHOST_JOINT_COLOR, -1)
        cv2.circle(overlay, pt, 8, (255, 255, 255), 1)
        cv2.putText(overlay, joint_labels[i], (pt[0] + 11, pt[1] + 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (220, 220, 220), 1, cv2.LINE_AA)

    # Header + target angles
    cv2.putText(overlay, "Ghost — align thumb here", (bx1 + 4, by1 + 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (200, 200, 200), 1, cv2.LINE_AA)
    cv2.putText(overlay, f"CMC:{TARGET_CMC} MCP:{TARGET_MCP} IP:{TARGET_IP}",
                (bx1 + 4, by2 - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (160, 160, 160), 1, cv2.LINE_AA)

    cv2.addWeighted(overlay, ALPHA, frame, 1 - ALPHA, 0, frame)

# ── Main ───────────────────────────────────────────────────────────
def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: Could not open webcam.")
        return

    print("Running — press Q to quit.")

    last_lengths = (60, 80, 60, 45)   # (wrist-CMC, CMC-MCP, MCP-IP, IP-Tip) defaults

    with mp_hands.Hands(
        max_num_hands=1,
        model_complexity=1,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.5,
    ) as hands:

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            h, w = frame.shape[:2]
            frame   = cv2.flip(frame, 1)
            rgb     = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb)

            if results.multi_hand_landmarks:
                lm = results.multi_hand_landmarks[0].landmark

                wrist = px(lm[WRIST], w, h)
                cmc   = px(lm[CMC],   w, h)
                mcp   = px(lm[MCP],   w, h)
                ip    = px(lm[IP],    w, h)
                tip   = px(lm[TIP],   w, h)

                # Angles
                cmc_angle = compute_angle(wrist, cmc, mcp)
                mcp_angle = compute_angle(cmc,   mcp, ip)
                ip_angle  = compute_angle(mcp,   ip,  tip)

                # Lengths
                len_wrist_cmc = compute_length(wrist, cmc)
                len_cmc_mcp   = compute_length(cmc, mcp)
                len_mcp_ip    = compute_length(mcp, ip)
                len_ip_tip    = compute_length(ip,  tip)
                last_lengths  = (len_wrist_cmc, len_cmc_mcp, len_mcp_ip, len_ip_tip)

                print(
                    f"CMC: {cmc_angle:>3}deg  MCP: {mcp_angle:>3}deg  IP: {ip_angle:>3}deg  |  "
                    f"W-CMC: {len_wrist_cmc:>3}px  CMC-MCP: {len_cmc_mcp:>3}px  MCP-IP: {len_mcp_ip:>3}px  IP-Tip: {len_ip_tip:>3}px",
                    end="\r"
                )

                # Ghost drawn first so real hand overlays it
                draw_ghost(frame, *last_lengths, w, h)

                # Real hand links
                draw_link(frame, wrist, cmc,  LINK_COLORS["cmc"])
                draw_link(frame, cmc,   mcp,  LINK_COLORS["mcp"])
                draw_link(frame, mcp,   ip,   LINK_COLORS["ip"])
                draw_link(frame, ip,    tip,  LINK_COLORS["tip"])

                draw_midpoint_label(frame, wrist, cmc, f"{len_wrist_cmc}px", LINK_COLORS["cmc"])
                draw_midpoint_label(frame, cmc,   mcp, f"{len_cmc_mcp}px",   LINK_COLORS["mcp"])
                draw_midpoint_label(frame, mcp,   ip,  f"{len_mcp_ip}px",    LINK_COLORS["ip"])
                draw_midpoint_label(frame, ip,    tip,  f"{len_ip_tip}px",   LINK_COLORS["tip"])

                draw_joint(frame, wrist, JOINT_COLORS[WRIST])
                draw_joint(frame, cmc,   JOINT_COLORS[CMC],  "CMC", cmc_angle)
                draw_joint(frame, mcp,   JOINT_COLORS[MCP],  "MCP", mcp_angle)
                draw_joint(frame, ip,    JOINT_COLORS[IP],   "IP",  ip_angle)
                draw_joint(frame, tip,   JOINT_COLORS[TIP],  "Tip")

                draw_hud(frame, cmc_angle, mcp_angle, ip_angle,
                         len_cmc_mcp, len_mcp_ip, len_ip_tip)
            else:
                draw_ghost(frame, *last_lengths, w, h)
                cv2.putText(frame, "Show your thumb to the camera", (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)

            cv2.imshow("Thumb Joint Tracker", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    cap.release()
    cv2.destroyAllWindows()
    print("\nDone.")

if __name__ == "__main__":
    main()
    