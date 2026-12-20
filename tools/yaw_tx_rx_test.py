#!/usr/bin/env python3
"""Standalone Yaw TX/RX step, overshoot, lag & feedforward diagnostic script.

Directly speaks the exact 38-byte vision-d serial protocol (no C++ rebuild,
no third-party Python packages required; pure Linux termios + struct).

Modes:
  1. Default (step sweep): sends relative Yaw steps (e.g. 0, +4, 0, -4, 0, +8, 0, -8, 0 deg)
     while locking Pitch at initial RX pitch (vel=0, acc=0, fire=0), measuring:
     dead-time (t10), rise time (t90), peak overshoot (deg & %), peak velocity,
     steady-state Err(RX-TX), RX_std, and coupled Pitch/Roll shake.
  2. --ff-test: holds TX_yaw constant at yaw0 and pulses ONLY yaw_vel (±60 deg/s)
     and yaw_acc (±400 deg/s^2) to directly verify whether lower-level firmware
     consumes velocity/acceleration feedforward.
  3. --ramp: replays a ~4.5 deg / 80 deg/s armor-switch ramp twice (FF=OFF vs FF=ON)
     to directly compare real switch overshoot with and without feedforward.
"""

import argparse
import glob
import math
import os
import select
import signal
import statistics
import struct
import sys
import termios
import time

# Exact wire constants matching io/gimbal/gimbal_protocol.hpp & gimbal.hpp
TX_PAYLOAD_SIZE = 36
GIMBAL_CMD_ID = 1
FIRE_CMD_ID = 2
VEL_CMD_ID = 3
ACC_CMD_ID = 4

GIMBAL_RECV_ID = 1
SHOOT_RECV_ID = 2
MIN_RX_PAYLOAD = 22
MAX_RX_PAYLOAD = 254

BAUD_MAP = {
    9600: termios.B9600,
    19200: termios.B19200,
    38400: termios.B38400,
    57600: termios.B57600,
    115200: termios.B115200,
    230400: termios.B230400,
    460800: termios.B460800,
    921600: termios.B921600,
}

DEFAULT_PORTS = [
    "/dev/serial/by-id/usb-YueLuEmbedded_Vision_Comm_port_206C327E4232-if00",
    "/dev/serial/by-id/usb-YueLuEmbedded_Vision_Comm_port_206C327D4232-if00",
    "/dev/gimbal",
]


def wrap_deg(angle_deg: float) -> float:
    """Wrap angle difference to (-180, 180] degrees."""
    return ((angle_deg + 180.0) % 360.0) - 180.0


def encode_tx_packet(
    control: bool,
    yaw_deg: float,
    pitch_deg: float,
    fire_flag: int = 0,
    yaw_vel_deg_s: float = 0.0,
    pitch_vel_deg_s: float = 0.0,
    yaw_acc_deg_s2: float = 0.0,
    pitch_acc_deg_s2: float = 0.0,
) -> bytes:
    """Encode exact 38-byte VisionToGimbal wire packet (raw wire degrees)."""
    if not control:
        yaw_deg = pitch_deg = 0.0
        yaw_vel_deg_s = pitch_vel_deg_s = 0.0
        yaw_acc_deg_s2 = pitch_acc_deg_s2 = 0.0
        fire_flag = 0
    return struct.pack(
        "<HHffHiHffHff",
        TX_PAYLOAD_SIZE,
        GIMBAL_CMD_ID,
        float(yaw_deg),
        float(pitch_deg),
        FIRE_CMD_ID,
        int(fire_flag),
        VEL_CMD_ID,
        float(yaw_vel_deg_s),
        float(pitch_vel_deg_s),
        ACC_CMD_ID,
        float(yaw_acc_deg_s2),
        float(pitch_acc_deg_s2),
    )


class FeedbackParser:
    """Exact Python mirror of io::FeedbackStreamParser + decode_feedback()."""

    def __init__(self) -> None:
        self.buf = bytearray()

    def feed(self, data: bytes):
        self.buf.extend(data)
        if len(self.buf) > (MAX_RX_PAYLOAD + 2) * 8:
            del self.buf[: len(self.buf) // 2]

        decoded = []
        while len(self.buf) >= 2:
            (payload_size,) = struct.unpack_from("<h", self.buf, 0)
            if payload_size < MIN_RX_PAYLOAD or payload_size > MAX_RX_PAYLOAD:
                del self.buf[0]
                continue
            frame_size = 2 + payload_size
            if len(self.buf) < frame_size:
                break
            payload = bytes(self.buf[2:frame_size])
            pkt = self._decode_payload(payload)
            if pkt is not None:
                decoded.append(pkt)
                del self.buf[:frame_size]
            else:
                del self.buf[0]
        return decoded

    @staticmethod
    def _decode_payload(payload: bytes):
        pos = 0
        n = len(payload)
        gimbal = None
        bullet_speed = None
        while pos < n:
            if pos + 2 > n:
                return None
            (block_id,) = struct.unpack_from("<h", payload, pos)
            pos += 2
            if block_id == GIMBAL_RECV_ID:
                if gimbal is not None or pos + 20 > n:
                    return None
                yaw, pitch, roll, mode, robot_id = struct.unpack_from("<fffii", payload, pos)
                pos += 20
                if not (math.isfinite(yaw) and math.isfinite(pitch) and math.isfinite(roll)):
                    return None
                gimbal = (yaw, pitch, roll, mode, robot_id)
            elif block_id == SHOOT_RECV_ID:
                if bullet_speed is not None or pos + 4 > n:
                    return None
                (bs,) = struct.unpack_from("<f", payload, pos)
                pos += 4
                if not math.isfinite(bs) or bs < 0.0:
                    return None
                bullet_speed = bs
            else:
                return None
        if gimbal is None:
            return None
        return {
            "yaw_deg": gimbal[0],
            "pitch_deg": gimbal[1],
            "roll_deg": gimbal[2],
            "mode": gimbal[3],
            "robot_id": gimbal[4],
            "bullet_speed": bullet_speed,
        }


def open_serial_port(preferred: str | None, baudrate: int) -> tuple[int, str]:
    candidates = []
    if preferred:
        candidates.append(preferred)
    for p in DEFAULT_PORTS:
        if p not in candidates:
            candidates.append(p)
    for p in sorted(glob.glob("/dev/serial/by-id/*")) + sorted(glob.glob("/dev/ttyACM*")):
        if p not in candidates:
            candidates.append(p)

    baud_const = BAUD_MAP.get(baudrate)
    if baud_const is None:
        raise ValueError(f"Unsupported baudrate: {baudrate}")

    last_err = None
    for path in candidates:
        if not os.path.exists(path):
            continue
        try:
            fd = os.open(path, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
            attrs = termios.tcgetattr(fd)
            attrs[0] = 0
            attrs[1] = 0
            attrs[2] = termios.CS8 | termios.CREAD | termios.CLOCAL
            attrs[3] = 0
            attrs[4] = baud_const
            attrs[5] = baud_const
            attrs[6][termios.VMIN] = 0
            attrs[6][termios.VTIME] = 0
            termios.tcsetattr(fd, termios.TCSANOW, attrs)
            termios.tcflush(fd, termios.TCIOFLUSH)
            return fd, path
        except OSError as exc:
            last_err = f"{path}: {exc}"
    raise RuntimeError(f"Failed to open any gimbal serial port (last error: {last_err})")


def read_available(fd: int, parser: FeedbackParser, timeout_s: float = 0.005):
    rlist, _, _ = select.select([fd], [], [], timeout_s)
    if not rlist:
        return []
    try:
        data = os.read(fd, 512)
    except BlockingIOError:
        return []
    if not data:
        return []
    return parser.feed(data)


def analyze_step_trace(
    trace: list[tuple[float, float, float, float]],
    start_yaw: float,
    target_yaw: float,
    hold_s: float,
    settle_s: float,
) -> dict:
    """Compute step response metrics from (elapsed_s, rx_yaw, rx_pitch, rx_roll) samples."""
    step_deg = wrap_deg(target_yaw - start_yaw)
    abs_step = abs(step_deg)
    sign = 1.0 if step_deg >= 0.0 else -1.0

    t10_ms = None
    t90_ms = None
    overshoot_deg = 0.0
    t_peak_ms = None
    peak_vel = 0.0

    # Smooth 5-sample velocity estimate
    for idx, (t, y, _p, _r) in enumerate(trace):
        prog = sign * wrap_deg(y - start_yaw)
        if abs_step >= 0.5:
            if t10_ms is None and prog >= 0.10 * abs_step:
                t10_ms = t * 1000.0
            if t90_ms is None and prog >= 0.90 * abs_step:
                t90_ms = t * 1000.0
            os_val = sign * wrap_deg(y - target_yaw)
            if t <= 1.2 and os_val > overshoot_deg:
                overshoot_deg = os_val
                t_peak_ms = t * 1000.0
        if idx >= 4:
            dt = t - trace[idx - 4][0]
            if dt > 0.002:
                vel = abs(wrap_deg(y - trace[idx - 4][1])) / dt
                if vel > peak_vel:
                    peak_vel = vel

    steady_start = max(0.5, hold_s - min(settle_s, hold_s * 0.5))
    steady_errs = [wrap_deg(y - target_yaw) for (t, y, _p, _r) in trace if t >= steady_start]
    if not steady_errs and trace:
        steady_errs = [wrap_deg(trace[-1][1] - target_yaw)]

    err_mean = statistics.mean(steady_errs) if steady_errs else 0.0
    rx_std = statistics.stdev(steady_errs) if len(steady_errs) >= 2 else 0.0

    rx_at_05 = None
    for (t, y, _p, _r) in trace:
        if t >= 0.5:
            rx_at_05 = wrap_deg(y - target_yaw)
            break
    drift = (err_mean - rx_at_05) if rx_at_05 is not None else 0.0

    pitches = [p for (_t, _y, p, _r) in trace]
    rolls = [r for (_t, _y, _p, r) in trace]
    pitch_pp = (max(pitches) - min(pitches)) if pitches else 0.0
    roll_pp = (max(rolls) - min(rolls)) if rolls else 0.0

    return {
        "step_deg": step_deg,
        "t10_ms": t10_ms,
        "t90_ms": t90_ms,
        "overshoot_deg": overshoot_deg,
        "overshoot_pct": (100.0 * overshoot_deg / abs_step) if abs_step >= 0.5 else 0.0,
        "t_peak_ms": t_peak_ms,
        "peak_vel": peak_vel,
        "err": err_mean,
        "rx_std": rx_std,
        "drift": drift,
        "pitch_pp": pitch_pp,
        "roll_pp": roll_pp,
        "n_steady": len(steady_errs),
    }


def run_self_test() -> None:
    pkt = encode_tx_packet(True, 179.5, 2.0, fire_flag=0, yaw_vel_deg_s=60.0, yaw_acc_deg_s2=-300.0)
    assert len(pkt) == 38, f"Expected 38 bytes, got {len(pkt)}"
    hdr = struct.unpack_from("<HHffHiHffHff", pkt, 0)
    assert hdr[0] == 36 and hdr[1] == 1 and abs(hdr[2] - 179.5) < 1e-4
    assert abs(hdr[7] - 60.0) < 1e-4 and abs(hdr[10] - (-300.0)) < 1e-4

    # Verify wrap-around across ±180°
    assert abs(wrap_deg(-178.0 - 179.0) - 3.0) < 1e-6
    assert abs(wrap_deg(179.0 - (-178.0)) - (-3.0)) < 1e-6

    # Synthetic underdamped step (+5 deg across ±180 boundary: 178 -> -177)
    trace = []
    for k in range(300):
        t = k * 0.01
        # rise by 0.08s, overshoot +0.8 deg at 0.11s, settle at +5.02 deg
        if t < 0.02:
            dy = 0.0
        elif t < 0.11:
            dy = 5.8 * (t - 0.02) / 0.09
        elif t < 0.25:
            dy = 5.8 - 0.78 * (t - 0.11) / 0.14
        else:
            dy = 5.02
        y = wrap_deg(178.0 + dy)
        trace.append((t, y, 2.0 + 0.2 * math.sin(t * 20.0), -2.5))
    m = analyze_step_trace(trace, 178.0, -177.0, 3.0, 1.0)
    assert abs(m["step_deg"] - 5.0) < 1e-5
    assert abs(m["overshoot_deg"] - 0.8) < 0.1
    assert abs(m["err"] - 0.02) < 0.02
    assert m["t10_ms"] is not None and m["t90_ms"] is not None
    print("[SELF-TEST] TX/RX codec, ±180° wrap & Yaw step metrics PASSED.")


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Test raw wire TX Yaw vs RX Yaw (step overshoot, lag, steady error, and feedforward check)."
    )
    ap.add_argument("--port", default=None, help="Serial device path (auto-detect if omitted)")
    ap.add_argument("--baud", type=int, default=115200, help="Baudrate (default: 115200)")
    ap.add_argument(
        "--angles",
        default="0,4,0,-4,0,8,0,-8,0",
        help="Comma-separated Yaw offsets (deg) relative to initial rx_yaw (default: 0,4,0,-4,0,8,0,-8,0)",
    )
    ap.add_argument(
        "--absolute",
        action="store_true",
        help="Interpret --angles as absolute wire yaw degrees instead of relative offsets",
    )
    ap.add_argument("--hold", type=float, default=3.0, help="Seconds to hold each Yaw step (default: 3.0)")
    ap.add_argument("--settle", type=float, default=1.0, help="Seconds from step end for steady-state stats (default: 1.0)")
    ap.add_argument("--rate", type=float, default=200.0, help="TX send frequency in Hz (default: 200)")
    ap.add_argument("--print-interval", type=float, default=0.3, help="Progress print interval in seconds (default: 0.3)")
    ap.add_argument(
        "--ff-test",
        action="store_true",
        help="Pulse ONLY yaw_vel (±60 deg/s) and yaw_acc (±400 deg/s^2) while holding TX_yaw fixed to verify if EC reads feedforward",
    )
    ap.add_argument(
        "--ramp",
        action="store_true",
        help="Replay a 4.5 deg / 80 deg/s armor-switch ramp twice: FF=OFF vs FF=ON (vel=1.0, acc=0.2)",
    )
    ap.add_argument("--monitor", action="store_true", help="Read-only mode: do not send TX, only print RX")
    ap.add_argument("--interactive", action="store_true", help="Interactive mode: type relative yaw offset (deg) and hold")
    ap.add_argument("--unsafe-range", action="store_true", help="Disable ±30 deg relative safety clamp")
    ap.add_argument("--self-test", action="store_true", help="Run offline self-test and exit")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return 0

    stop = False

    def handle_sig(_signum, _frame):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGINT, handle_sig)
    signal.signal(signal.SIGTERM, handle_sig)

    fd, port_used = open_serial_port(args.port, args.baud)
    parser = FeedbackParser()
    print(f"[YawTest] Opened {port_used} @ {args.baud} bps")
    print("[YawTest] Waiting for first RX feedback frame...")

    latest = None
    t_wait = time.monotonic()
    while not stop and latest is None:
        frames = read_available(fd, parser, timeout_s=0.05)
        if frames:
            latest = frames[-1]
            break
        if time.monotonic() - t_wait > 3.0:
            os.close(fd)
            print("[YawTest] ERROR: No valid RX feedback received within 3 seconds.", file=sys.stderr)
            return 1

    if stop or latest is None:
        os.close(fd)
        return 0

    yaw0 = latest["yaw_deg"]
    pitch0 = latest["pitch_deg"]
    print(
        f"[YawTest] Initial RX: yaw={yaw0:+.3f} deg, pitch={pitch0:+.3f} deg, "
        f"roll={latest['roll_deg']:+.3f} deg, mode={latest['mode']}, robot_id={latest['robot_id']}"
    )
    if latest["mode"] == 0 and not args.monitor:
        print("[YawTest] WARNING: 下位机当前 mode=0 (非自瞄模式)，请切到自瞄模式否则云台不会响应 TX！")

    try:
        if args.monitor:
            print("[YawTest] Read-only monitor mode (Ctrl+C to exit)...")
            last_print = 0.0
            while not stop:
                frames = read_available(fd, parser, timeout_s=0.02)
                if frames:
                    latest = frames[-1]
                now = time.monotonic()
                if now - last_print >= 0.1:
                    print(
                        f"RX | yaw={latest['yaw_deg']:+8.3f}° (Δ={wrap_deg(latest['yaw_deg']-yaw0):+7.3f}°)  "
                        f"pitch={latest['pitch_deg']:+7.3f}°  roll={latest['roll_deg']:+7.3f}°  mode={latest['mode']}"
                    )
                    last_print = now
            return 0

        tx_period = 1.0 / max(10.0, args.rate)

        def clamp_yaw(target_deg: float) -> float:
            if args.unsafe_range:
                return wrap_deg(target_deg)
            rel = wrap_deg(target_deg - yaw0)
            rel = max(-30.0, min(30.0, rel))
            return wrap_deg(yaw0 + rel)

        def run_ff_test():
            nonlocal latest
            print(
                f"\n[YawTest] === 前馈探测测试 (TX_yaw 死锁在 {yaw0:+.2f}°, TX_pitch={pitch0:+.2f}°) ==="
            )
            print("  原理: 保持位置目标 TX_yaw 不变，只脉冲发送 yaw_vel / yaw_acc。")
            print("  若下位机接入了前馈，云台会出现明显偏转(|ΔRX|>0.3°)；若未接入则纹丝不动。")
            phases = [
                ("基线 (vel=0, acc=0)", 1.2, 0.0, 0.0),
                ("速度前馈 +60°/s", 0.7, +60.0, 0.0),
                ("归零恢复", 1.2, 0.0, 0.0),
                ("速度前馈 -60°/s", 0.7, -60.0, 0.0),
                ("归零恢复", 1.2, 0.0, 0.0),
                ("加速度前馈 +400°/s²", 0.7, 0.0, +400.0),
                ("归零恢复", 1.2, 0.0, 0.0),
                ("加速度前馈 -400°/s²", 0.7, 0.0, -400.0),
                ("结束归零", 0.8, 0.0, 0.0),
            ]
            vel_resp = []
            acc_resp = []
            for name, dur, yv, ya in phases:
                if stop:
                    break
                t_s = time.monotonic()
                last_tx = 0.0
                deltas = []
                while not stop and (time.monotonic() - t_s) < dur:
                    now = time.monotonic()
                    if now - last_tx >= tx_period:
                        os.write(
                            fd,
                            encode_tx_packet(
                                True, yaw0, pitch0, fire_flag=0, yaw_vel_deg_s=yv, yaw_acc_deg_s2=ya
                            ),
                        )
                        last_tx = now
                    frs = read_available(fd, parser, timeout_s=min(0.004, tx_period * 0.5))
                    if frs:
                        latest = frs[-1]
                        for fr in frs:
                            deltas.append(wrap_deg(fr["yaw_deg"] - yaw0))
                if not deltas:
                    deltas = [wrap_deg(latest["yaw_deg"] - yaw0)]
                max_abs = max(abs(d) for d in deltas)
                signed_peak = max(deltas, key=abs)
                mean_d = statistics.mean(deltas)
                print(
                    f"  {name:<22s} | mean ΔRX={mean_d:+6.3f}°  peak ΔRX={signed_peak:+6.3f}°  (|max|={max_abs:.3f}°, mode={latest['mode']})"
                )
                if abs(yv) > 1.0:
                    vel_resp.append(max_abs)
                if abs(ya) > 1.0:
                    acc_resp.append(max_abs)
            print("------------------------------------------------------------------")
            if vel_resp:
                mv = max(vel_resp)
                print(
                    f"速度前馈结论: 峰值偏转 {mv:.3f}° -> "
                    + ("【下位机已接入 yaw_vel 前馈！】" if mv > 0.30 else "【下位机未接入或极弱 yaw_vel 前馈】")
                )
            if acc_resp:
                ma = max(acc_resp)
                print(
                    f"加速度前馈结论: 峰值偏转 {ma:.3f}° -> "
                    + ("【下位机已接入 yaw_acc 前馈！】" if ma > 0.30 else "【下位机未接入或极弱 yaw_acc 前馈】")
                )

        def run_ramp_ab_test():
            nonlocal latest
            amp = 4.5
            ramp_s = 0.060  # 4.5 deg / 0.060 s = 75 deg/s, matching real armor switch
            hold_s = 1.2
            print(
                f"\n[YawTest] === 模拟真实换板斜坡 A/B 对比 (±{amp:.1f}°, {amp/ramp_s:.0f}°/s, 锁 Pitch={pitch0:+.2f}°) ==="
            )
            for label, v_scale, a_scale in [
                ("A组: 无前馈 (vel=0, acc=0)", 0.0, 0.0),
                ("B组: 有前馈 (vel=1.0, acc=0.2)", 1.0, 0.2),
            ]:
                if stop:
                    break
                print(f"\n>>> {label}")
                # First settle at yaw0 for 1.0s
                t_s = time.monotonic()
                last_tx = 0.0
                while not stop and (time.monotonic() - t_s) < 1.0:
                    now = time.monotonic()
                    if now - last_tx >= tx_period:
                        os.write(fd, encode_tx_packet(True, yaw0, pitch0))
                        last_tx = now
                    frs = read_available(fd, parser, timeout_s=0.003)
                    if frs:
                        latest = frs[-1]

                # Execute +4.5 deg smooth cosine ramp (S-curve) and measure overshoot
                trace = []
                t_s = time.monotonic()
                last_tx = 0.0
                target_end = clamp_yaw(yaw0 + amp)
                while not stop:
                    now = time.monotonic()
                    el = now - t_s
                    if el >= hold_s:
                        break
                    if el < ramp_s:
                        u = el / ramp_s
                        # smooth cosine S-curve: y = 0.5*(1 - cos(pi*u))
                        dy = 0.5 * amp * (1.0 - math.cos(math.pi * u))
                        vy = 0.5 * amp * (math.pi / ramp_s) * math.sin(math.pi * u)
                        ay = 0.5 * amp * ((math.pi / ramp_s) ** 2) * math.cos(math.pi * u)
                    else:
                        dy, vy, ay = amp, 0.0, 0.0
                    tx_y = clamp_yaw(yaw0 + dy)
                    if now - last_tx >= tx_period:
                        os.write(
                            fd,
                            encode_tx_packet(
                                True,
                                tx_y,
                                pitch0,
                                fire_flag=0,
                                yaw_vel_deg_s=v_scale * vy,
                                yaw_acc_deg_s2=a_scale * ay,
                            ),
                        )
                        last_tx = now
                    frs = read_available(fd, parser, timeout_s=0.002)
                    if frs:
                        latest = frs[-1]
                        for fr in frs:
                            trace.append((el, fr["yaw_deg"], fr["pitch_deg"], fr["roll_deg"]))
                m = analyze_step_trace(trace, yaw0, target_end, hold_s, 0.4)
                t10_s = f"{m['t10_ms']:.0f}ms" if m["t10_ms"] is not None else " --- "
                t90_s = f"{m['t90_ms']:.0f}ms" if m["t90_ms"] is not None else " --- "
                tpk_s = f"{m['t_peak_ms']:.0f}ms" if m["t_peak_ms"] is not None else " --- "
                print(
                    f"  结果: t10={t10_s}  t90={t90_s}  峰值时刻={tpk_s}  "
                    f"超调=+{m['overshoot_deg']:.3f}° ({m['overshoot_pct']:.1f}%)  "
                    f"峰值速度={m['peak_vel']:.1f}°/s  稳态Err={m['err']:+.3f}°  Pitch抖动={m['pitch_pp']:.3f}°"
                )
                # Return to yaw0 smoothly
                t_s = time.monotonic()
                while not stop and (time.monotonic() - t_s) < 0.8:
                    now = time.monotonic()
                    if now - last_tx >= tx_period:
                        os.write(fd, encode_tx_packet(True, yaw0, pitch0))
                        last_tx = now
                    frs = read_available(fd, parser, timeout_s=0.003)
                    if frs:
                        latest = frs[-1]

        def hold_target(target_yaw: float, start_yaw: float, hold_s: float, label: str):
            nonlocal latest
            target_yaw = clamp_yaw(target_yaw)
            t_start = time.monotonic()
            last_tx = 0.0
            last_print = -1.0
            trace = []
            rel_tx = wrap_deg(target_yaw - yaw0)
            step_d = wrap_deg(target_yaw - start_yaw)
            print(
                f"\n>>> [{label}] TX_yaw={target_yaw:+.2f}° (相对={rel_tx:+.2f}°, 阶跃={step_d:+.2f}° | 保持 {hold_s:.1f}s, pitch锁={pitch0:+.2f}°, vel=0, acc=0)"
            )
            while not stop:
                now = time.monotonic()
                elapsed = now - t_start
                if elapsed >= hold_s:
                    break
                if now - last_tx >= tx_period:
                    os.write(fd, encode_tx_packet(True, target_yaw, pitch0, fire_flag=0))
                    last_tx = now
                frames = read_available(fd, parser, timeout_s=min(0.002, tx_period * 0.5))
                if frames:
                    latest = frames[-1]
                    for fr in frames:
                        trace.append((elapsed, fr["yaw_deg"], fr["pitch_deg"], fr["roll_deg"]))
                if last_print < 0.0 or (now - last_print) >= args.print_interval:
                    err = wrap_deg(latest["yaw_deg"] - target_yaw)
                    perr = latest["pitch_deg"] - pitch0
                    print(
                        f"    t={elapsed:4.1f}s | TX={target_yaw:+7.2f}°  RX={latest['yaw_deg']:+7.2f}°  "
                        f"Err(RX-TX)={err:+7.3f}°  (Δpitch={perr:+.2f}° mode={latest['mode']})"
                    )
                    last_print = now

            m = analyze_step_trace(trace, start_yaw, target_yaw, hold_s, args.settle)
            m["label"] = label
            m["tx"] = target_yaw
            m["rel_tx"] = rel_tx
            m["mode"] = latest["mode"]
            return m

        if args.ff_test:
            run_ff_test()
            return 0

        if args.ramp:
            run_ramp_ab_test()
            return 0

        if args.interactive:
            print("[YawTest] Interactive mode: 输入目标相对 Yaw 偏移角度（如 +5、-5、0），输入 q 退出。")
            prev_yaw = yaw0
            while not stop:
                try:
                    raw = input("target rel yaw_deg (q to quit): ").strip()
                except EOFError:
                    break
                if not raw or raw.lower() in ("q", "quit", "exit"):
                    break
                try:
                    val = float(raw)
                except ValueError:
                    print("  请输入数字（单位：度）")
                    continue
                tgt = clamp_yaw(val if args.absolute else yaw0 + val)
                res = hold_target(tgt, prev_yaw, args.hold, f"manual {val:+.1f}°")
                prev_yaw = tgt
                print(
                    f"    [汇总] t10={res['t10_ms']}ms t90={res['t90_ms']}ms 超调=+{res['overshoot_deg']:.3f}° "
                    f"({res['overshoot_pct']:.1f}%) 稳态Err={res['err']:+.3f}°±{res['rx_std']:.3f}° Pitch抖动={res['pitch_pp']:.2f}°"
                )
            return 0

        raw_angles = [float(x.strip()) for x in args.angles.split(",") if x.strip()]
        targets = [clamp_yaw(a if args.absolute else yaw0 + a) for a in raw_angles]
        print(
            f"[YawTest] Running {len(targets)} yaw steps x {args.hold:.1f}s "
            f"({'absolute wire' if args.absolute else 'relative'} deg): "
            + ", ".join(f"{a:+.1f}°" for a in raw_angles)
        )
        results = []
        prev_yaw = yaw0
        for idx, tgt in enumerate(targets, 1):
            if stop:
                break
            d_step = wrap_deg(tgt - prev_yaw)
            arrow = " ←" if d_step > 0.1 else (" →" if d_step < -0.1 else "")
            res = hold_target(tgt, prev_yaw, args.hold, f"step {idx}/{len(targets)}{arrow}")
            results.append(res)
            prev_yaw = tgt

        if results:
            print("\n============================= YAW 阶跃响应汇总 (vel=0, acc=0) =============================")
            print(
                f"{'Step':<12s} {'ΔStep':>7s} {'t10':>6s} {'t90':>6s} {'超调(°)':>8s} {'超调%':>6s} "
                f"{'峰速':>7s} {'稳态Err':>9s} {'RX_std':>7s} {'Pitch抖':>7s} {'Roll抖':>7s}"
            )
            for r in results:
                t10 = f"{r['t10_ms']:4.0f}ms" if r["t10_ms"] is not None else "   ---"
                t90 = f"{r['t90_ms']:4.0f}ms" if r["t90_ms"] is not None else "   ---"
                os_s = f"+{r['overshoot_deg']:.3f}" if abs(r["step_deg"]) >= 0.5 else "   ---  "
                osp_s = f"{r['overshoot_pct']:5.1f}%" if abs(r["step_deg"]) >= 0.5 else "   ---"
                print(
                    f"{r['label']:<12s} {r['step_deg']:+7.2f} {t10:>6s} {t90:>6s} {os_s:>8s} {osp_s:>6s} "
                    f"{r['peak_vel']:6.1f} {r['err']:+9.3f} {r['rx_std']:7.4f} {r['pitch_pp']:7.3f} {r['roll_pp']:7.3f}"
                )
            active = [r for r in results if abs(r["step_deg"]) >= 0.5]
            if active:
                max_os = max(r["overshoot_deg"] for r in active)
                max_os_pct = max(r["overshoot_pct"] for r in active)
                mean_err = statistics.mean(r["err"] for r in active)
                max_ppp = max(r["pitch_pp"] for r in active)
                t90s = [r["t90_ms"] for r in active if r["t90_ms"] is not None]
                t90_med = statistics.median(t90s) if t90s else 0.0
                print("-------------------------------------------------------------------------------------------")
                print(
                    f"稳态Err均值: {mean_err:+.3f}° | t90中位: {t90_med:.0f}ms | 最大超调: +{max_os:.3f}° ({max_os_pct:.1f}%) | 最大Pitch耦合抖动: {max_ppp:.3f}°"
                )
                if max_os_pct > 12.0 or max_os > 0.5:
                    print("结论: 无前馈纯位置阶跃下 Yaw 已存在明显欠阻尼超调，请检查下位机 Yaw 环阻尼/PID 或机械间隙。")
                elif abs(mean_err) > 0.25:
                    print("结论: Yaw 存在明显稳态静差，请检查积分项或摩擦死区。")
                else:
                    print("结论: 纯位置阶跃下 Yaw 阻尼与稳态精度良好；建议再跑 --ff-test / --ramp 检查是否由前馈引起超调。")
        return 0
    finally:
        try:
            release_pkt = encode_tx_packet(False, 0.0, 0.0, fire_flag=0)
            for _ in range(5):
                os.write(fd, release_pkt)
                time.sleep(0.005)
        except OSError:
            pass
        os.close(fd)
        print("[YawTest] 已释放控制 (control=0, fire=0) 并关闭串口。")


if __name__ == "__main__":
    raise SystemExit(main())
