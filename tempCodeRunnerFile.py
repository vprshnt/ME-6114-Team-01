import cv2
import mediapipe as mp
import numpy as np

mp_hands   = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

WRIST, CMC, MCP, IP, TIP = 0, 1, 2, 3, 4

# ── Angle at joint B between links A-B and B-C ───────────────────
def compute_angle(A, B, C):
    v1 = np.array([A[0] - B[0], A[1] - B[1]], dtype=float)
    v2 = np.array([C[0] - B[0], C[1] - B[1]], dtype=float)
    cos_a = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-6)
    return int(np.degrees(np.arccos(np.clip(cos_a, -1.0, 1.0))))

# ── Euclidean distance between two pixel points ───────────────────
def compute_length(A, B):
    return int(np.linalg.norm(np.array(A, dtype=float) - np.array(B, dtype=float)))

# ── Helpers ───────────────────────────────────────────────────────
LINK_COLORS = {
    "cmc": (0,  165, 255),   # orange
    "mcp": (0,  200,  80),   # green
    "ip":  (255, 80,  80),   # red-blue
    "tip": (180,  0, 255),   # purple
}
JOINT_COLORS = {
    WRIST: (180, 180, 180),
    CMC:   (0,  165, 255),
    MCP:   (0,  200,  80),
    IP:    (255, 80,  80),
    TIP:   (180,  0, 255),
}

def px(lm, w, h):
    return (int(lm.x * w), int(lm.y * h))

def draw_link(frame, p1, p2, color):
    cv2.line(frame, p1, p2, color, 4, cv2.LINE_AA)

def draw_midpoint_label(frame, p1, p2, text, color):
    """Draw a length label at the midpoint of a link."""
    mx = (p1[0] + p2[0]) // 2 + 10
    my = (p1[1] + p2[1]) // 2
    cv2.putText(frame, text, (mx, my),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2, cv2.LINE_AA)

def draw_joint(frame, pt, color, label=None, angle=None):
    cv2.circle(frame, pt, 10, color, -1)
    cv2.circle(frame, pt, 10, (255, 255, 255), 2)
    if label:
        cv2.putText(frame, label, (pt[0] - 18, pt[1] - 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    if angle is not None:
        cv2.putText(frame, f"{angle}deg", (pt[0] - 22, pt[1] - 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)

def draw_hud(frame, cmc_a, mcp_a, ip_a, l1, l2, l3):
    """HUD panel showing all angles and link lengths."""
    overlay = frame.copy()
    cv2.rectangle(overlay, (10, 10), (260, 175), (30, 30, 30), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

    # Section header
    cv2.putText(frame, "-- Angles --", (18, 36),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1, cv2.LINE_AA)

    angle_rows = [
        ("CMC", cmc_a, JOINT_COLORS[CMC]),
        ("MCP", mcp_a, JOINT_COLORS[MCP]),
        ("IP",  ip_a,  JOINT_COLORS[IP]),
    ]
    for i, (name, val, color) in enumerate(angle_rows):
        y = 58 + i * 24
        cv2.putText(frame, f"{name} angle : {val:>3} deg", (18, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2, cv2.LINE_AA)

    cv2.putText(frame, "-- Link lengths (px) --", (18, 132),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1, cv2.LINE_AA)

    length_rows = [
        ("CMC-MCP", l1, LINK_COLORS["cmc"]),
        ("MCP-IP",  l2, LINK_COLORS["mcp"]),
        ("IP-Tip",  l3, LINK_COLORS["ip"]),
    ]
    for i, (name, val, color) in enumerate(length_rows):
        y = 152 + i * 22
        cv2.putText(frame, f"{name} : {val:>3} px", (18, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2, cv2.LINE_AA)

# ── Main ──────────────────────────────────────────────────────────
def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: Could not open webcam.")
        return

    print("Running — press Q to quit.")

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

                # Link lengths in pixels
                len_cmc_mcp = compute_length(cmc, mcp)
                len_mcp_ip  = compute_length(mcp, ip)
                len_ip_tip  = compute_length(ip,  tip)

                # Print to terminal
                print(
                    f"CMC: {cmc_angle:>3}deg  MCP: {mcp_angle:>3}deg  IP: {ip_angle:>3}deg  |  "
                    f"CMC-MCP: {len_cmc_mcp:>3}px  MCP-IP: {len_mcp_ip:>3}px  IP-Tip: {len_ip_tip:>3}px",
                    end="\r"
                )

                # Draw links
                draw_link(frame, wrist, cmc, LINK_COLORS["cmc"])
                draw_link(frame, cmc,   mcp, LINK_COLORS["mcp"])
                draw_link(frame, mcp,   ip,  LINK_COLORS["ip"])
                draw_link(frame, ip,    tip,  LINK_COLORS["tip"])

                # Draw length labels on each link
                draw_midpoint_label(frame, cmc, mcp, f"{len_cmc_mcp}px", LINK_COLORS["cmc"])
                draw_midpoint_label(frame, mcp, ip,  f"{len_mcp_ip}px",  LINK_COLORS["mcp"])
                draw_midpoint_label(frame, ip,  tip,  f"{len_ip_tip}px",  LINK_COLORS["ip"])

                # Draw joints
                draw_joint(frame, wrist, JOINT_COLORS[WRIST])
                draw_joint(frame, cmc,   JOINT_COLORS[CMC],  "CMC", cmc_angle)
                draw_joint(frame, mcp,   JOINT_COLORS[MCP],  "MCP", mcp_angle)
                draw_joint(frame, ip,    JOINT_COLORS[IP],   "IP",  ip_angle)
                draw_joint(frame, tip,   JOINT_COLORS[TIP],  "Tip")

                # HUD
                draw_hud(frame, cmc_angle, mcp_angle, ip_angle,
                         len_cmc_mcp, len_mcp_ip, len_ip_tip)

            else:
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