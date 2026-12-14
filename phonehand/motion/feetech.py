"""Feetech SCS / STS serial-bus servo protocol (half-duplex TTL, 1 Mbps).

Packet:  FF FF ID LEN INSTR PARAM... CHK      LEN = n_params + 2,  CHK = ~(ID + LEN + INSTR + sum(params)) & 0xFF
STS-series registers are little-endian, SCS-series (SCS0009) big-endian.

Only the subset the hand needs is implemented: ping, read, write, sync-write of goal position,
torque enable/limit, present position/load, and a MockBus that simulates servos for tests and the
simulator (position slew at the rated speed, quantisation, gear backlash).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

INST_PING = 0x01
INST_READ = 0x02
INST_WRITE = 0x03
INST_SYNC_WRITE = 0x83

# STS3215 / SCS0009 control table (shared addresses)
REG_ID = 5
REG_MIN_ANGLE = 9
REG_MAX_ANGLE = 11
REG_MAX_TORQUE = 16          # EEPROM: power-on torque limit, 0..1000
REG_TORQUE_ENABLE = 40
REG_ACC = 41                 # STS only
REG_GOAL_POSITION = 42
REG_GOAL_TIME = 44
REG_GOAL_SPEED = 46
REG_TORQUE_LIMIT = 48        # RAM torque limit, 0..1000 (x0.1 %)
REG_LOCK = 55
REG_PRESENT_POSITION = 56
REG_PRESENT_SPEED = 58
REG_PRESENT_LOAD = 60
REG_PRESENT_VOLTAGE = 62
REG_PRESENT_TEMPERATURE = 63
REG_MOVING = 66


def checksum(body: Iterable[int]) -> int:
    return (~sum(body)) & 0xFF


def packet(sid: int, instr: int, params: Sequence[int] = ()) -> bytes:
    body = [sid & 0xFF, len(params) + 2, instr] + [p & 0xFF for p in params]
    return bytes([0xFF, 0xFF] + body + [checksum(body)])


def u16(v: int, endian: str) -> List[int]:
    v &= 0xFFFF
    lo, hi = v & 0xFF, (v >> 8) & 0xFF
    return [lo, hi] if endian == "little" else [hi, lo]


def from_u16(b: Sequence[int], endian: str) -> int:
    return (b[0] | (b[1] << 8)) if endian == "little" else ((b[0] << 8) | b[1])


def sts_signed(v: int, sign_bit: int = 15) -> int:
    """STS sign-magnitude values (speed, load) -> int."""
    mag = v & ((1 << sign_bit) - 1)
    return -mag if v & (1 << sign_bit) else mag


def parse_status(data: bytes) -> Tuple[int, int, bytes]:
    """Parse one status packet -> (id, error, params). Raises ValueError on a malformed packet."""
    if len(data) < 6 or data[0] != 0xFF or data[1] != 0xFF:
        raise ValueError("bad header")
    sid, ln, err = data[2], data[3], data[4]
    if len(data) < 4 + ln:
        raise ValueError("short packet")
    params = data[5:3 + ln]
    if checksum(data[2:3 + ln]) != data[3 + ln]:
        raise ValueError("bad checksum")
    return sid, err, bytes(params)


def sync_write_packet(addr: int, items: Dict[int, Sequence[int]]) -> bytes:
    """Sync write: same register block to many servos in one packet (broadcast id 0xFE)."""
    n = len(next(iter(items.values())))
    params = [addr, n]
    for sid, data in items.items():
        if len(data) != n:
            raise ValueError("all sync-write payloads must have the same length")
        params += [sid] + list(data)
    return packet(0xFE, INST_SYNC_WRITE, params)


@dataclass
class ServoModel:
    endian: str = "little"            # "little" for STS3215, "big" for SCS0009
    steps: int = 4096                 # steps per revolution
    deg_per_s: float = 270.0          # no-load speed
    backlash_deg: float = 0.5


class Bus:
    """Real bus over a pyserial-like port (write(bytes), read(n) -> bytes, reset_input_buffer())."""

    def __init__(self, port, models: Dict[int, ServoModel], timeout: float = 0.02):
        self.port, self.models, self.timeout = port, models, timeout

    def _txrx(self, pkt: bytes, expect: Optional[int]) -> Optional[Tuple[int, int, bytes]]:
        if hasattr(self.port, "reset_input_buffer"):
            self.port.reset_input_buffer()
        self.port.write(pkt)
        if expect is None:
            return None
        data = self.port.read(6 + expect)
        return parse_status(data)

    def ping(self, sid: int) -> bool:
        try:
            return self._txrx(packet(sid, INST_PING), 0)[0] == sid
        except (ValueError, TypeError, IndexError):
            return False

    def write(self, sid: int, addr: int, data: Sequence[int]) -> None:
        self._txrx(packet(sid, INST_WRITE, [addr] + list(data)), 0)

    def read(self, sid: int, addr: int, n: int) -> bytes:
        _, err, params = self._txrx(packet(sid, INST_READ, [addr, n]), n)
        if err:
            raise IOError(f"servo {sid} error 0x{err:02x}")
        return params

    def write_u16(self, sid: int, addr: int, v: int) -> None:
        self.write(sid, addr, u16(v, self.models[sid].endian))

    def read_u16(self, sid: int, addr: int) -> int:
        return from_u16(self.read(sid, addr, 2), self.models[sid].endian)

    def torque(self, sid: int, on: bool) -> None:
        self.write(sid, REG_TORQUE_ENABLE, [1 if on else 0])

    def set_torque_limit(self, sid: int, frac: float) -> None:
        self.write_u16(sid, REG_TORQUE_LIMIT, int(round(1000 * max(0.0, min(1.0, frac)))))

    def cap_torque(self, sids: Sequence[int], frac: float) -> None:
        """Torque cap (fraction of stall): the power-on limit in EEPROM (unlock, write, lock) and the running
        limit in RAM, so it holds from the first power-up on."""
        v = int(round(1000 * max(0.0, min(1.0, frac))))
        for sid in sids:
            self.write(sid, REG_LOCK, [0])
            self.write_u16(sid, REG_MAX_TORQUE, v)
            self.write(sid, REG_LOCK, [1])
            self.write_u16(sid, REG_TORQUE_LIMIT, v)

    def configure_shoulder(self, sids: Sequence[int] = (16, 17), frac: Optional[float] = None) -> None:
        """Cap the shoulder servos' torque at what the printed 12T pinion can take (params.ShoulderSpec)."""
        from ..model.params import SHOULDER
        self.cap_torque(sids, SHOULDER.max_torque_frac if frac is None else frac)

    def configure_tendons(self, sids: Optional[Sequence[int]] = None, frac: Optional[float] = None) -> None:
        """Cap the forearm (tendon capstan) servos' torque so a stalled finger cannot pull its Dyneema tendon
        past what the crimps hold (params.TENDON_TORQUE_FRAC; see the tendon/ items of the analysis)."""
        from ..model.params import TENDON_TORQUE_FRAC
        from .tendon import SERVO_IDS
        if sids is None:                    # every capstan; not wrist_b, whose pushrod has no tendon to protect
            sids = sorted(v for k, v in SERVO_IDS.items() if v <= 15 and k != "wrist_b")
        self.cap_torque(sids, TENDON_TORQUE_FRAC if frac is None else frac)

    def sync_goal(self, goals: Dict[int, int], speed: int = 0, acc: int = 0) -> None:
        """Goal position (+ time 0 + speed) for many servos at once (same endian family per call)."""
        by_endian: Dict[str, Dict[int, List[int]]] = {}
        for sid, pos in goals.items():
            e = self.models[sid].endian
            by_endian.setdefault(e, {})[sid] = u16(pos, e) + u16(0, e) + u16(speed, e)
        for items in by_endian.values():
            self._txrx(sync_write_packet(REG_GOAL_POSITION, items), None)

    def present_position(self, sid: int) -> int:
        return self.read_u16(sid, REG_PRESENT_POSITION)


@dataclass
class _SimServo:
    model: ServoModel
    pos: float = 2048.0                # output shaft position (steps)
    motor: float = 2048.0              # motor-side position before the gear backlash
    goal: float = 2048.0
    torque_on: bool = False
    torque_limit: int = 1000
    regs: Dict[int, int] = field(default_factory=dict)


class MockBus(Bus):
    """In-memory servos that speak the same packets (used by the simulator and the tests)."""

    def __init__(self, models: Dict[int, ServoModel]):
        super().__init__(port=None, models=models)
        self.servos = {sid: _SimServo(m) for sid, m in models.items()}
        self.t = time.monotonic()
        self.sent: List[bytes] = []

    def step(self, dt: float) -> None:
        for s in self.servos.values():
            if not s.torque_on:
                continue
            vmax = s.model.deg_per_s / 360.0 * s.model.steps * dt
            d = s.goal - s.motor
            s.motor += max(-vmax, min(vmax, d))
            bl = s.model.backlash_deg / 360.0 * s.model.steps / 2
            if s.motor - s.pos > bl:
                s.pos = s.motor - bl
            elif s.pos - s.motor > bl:
                s.pos = s.motor + bl

    def _txrx(self, pkt: bytes, expect: Optional[int]):
        self.sent.append(pkt)
        sid, ln, instr = pkt[2], pkt[3], pkt[4]
        params = list(pkt[5:3 + ln])
        if checksum(pkt[2:3 + ln]) != pkt[3 + ln]:
            raise ValueError("bad checksum")
        if instr == INST_SYNC_WRITE:
            addr, n = params[0], params[1]
            rest = params[2:]
            for k in range(0, len(rest), n + 1):
                self._write(rest[k], addr, rest[k + 1:k + 1 + n])
            return None
        if sid not in self.servos:
            raise ValueError("no such servo")
        s = self.servos[sid]
        if instr == INST_PING:
            return sid, 0, b""
        if instr == INST_WRITE:
            self._write(sid, params[0], params[1:])
            return sid, 0, b""
        if instr == INST_READ:
            addr, n = params
            e = s.model.endian
            if addr == REG_PRESENT_POSITION:
                data = bytes(u16(int(round(s.pos)) % 65536, e))
            else:
                v = s.regs.get(addr, 0)
                data = bytes(u16(v, e))[:n]
            # round-trip through a real status packet to exercise the parser
            st = bytes([0xFF, 0xFF, sid, len(data) + 2, 0]) + data
            st += bytes([checksum(st[2:])])
            return parse_status(st)
        raise ValueError(f"instruction 0x{instr:02x} not supported")

    def _write(self, sid: int, addr: int, data: Sequence[int]) -> None:
        s = self.servos[sid]
        e = s.model.endian
        if addr == REG_TORQUE_ENABLE:
            s.torque_on = bool(data[0])
            if s.torque_on:
                s.goal = s.motor = s.pos
        elif addr == REG_GOAL_POSITION:
            s.goal = float(from_u16(data[:2], e))
        elif addr == REG_TORQUE_LIMIT:
            s.torque_limit = from_u16(data[:2], e)
        else:
            if len(data) >= 2:
                s.regs[addr] = from_u16(data[:2], e)
            elif data:
                s.regs[addr] = data[0]
