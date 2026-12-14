from phonehand.motion import feetech as F


def test_ping_packet_matches_datasheet():
    # Feetech manual example: ping servo 1 -> FF FF 01 02 01 FB
    assert F.packet(1, F.INST_PING) == bytes([0xFF, 0xFF, 0x01, 0x02, 0x01, 0xFB])


def test_endianness():
    assert F.u16(0x0123, "little") == [0x23, 0x01]       # STS3215
    assert F.u16(0x0123, "big") == [0x01, 0x23]          # SCS0009
    for e in ("little", "big"):
        assert F.from_u16(F.u16(3000, e), e) == 3000


def test_status_parser_rejects_bad_checksum():
    st = bytes([0xFF, 0xFF, 3, 4, 0, 0x10, 0x20])
    good = st + bytes([F.checksum(st[2:])])
    assert F.parse_status(good) == (3, 0, bytes([0x10, 0x20]))
    bad = good[:-1] + bytes([(good[-1] + 1) & 0xFF])
    try:
        F.parse_status(bad)
    except ValueError:
        pass
    else:
        raise AssertionError("bad checksum accepted")


def test_sync_write_and_mock_slew_with_mixed_endianness():
    bus = F.MockBus({1: F.ServoModel("little", 4096, 270.0, 0.5), 20: F.ServoModel("big", 1024, 360.0, 1.0)})
    for sid in (1, 20):
        bus.torque(sid, True)
    bus.sync_goal({1: 3000, 20: 700})
    assert any(p[4] == F.INST_SYNC_WRITE for p in bus.sent)
    for _ in range(200):
        bus.step(0.01)
    assert abs(bus.present_position(1) - 3000) <= 6         # backlash half-band
    assert abs(bus.present_position(20) - 700) <= 2


def test_shoulder_torque_cap_protects_the_printed_pinion():
    from phonehand.model.params import SHOULDER as S
    bus = F.MockBus({16: F.ServoModel(), 17: F.ServoModel()})
    bus.configure_shoulder()
    v = int(round(1000 * S.max_torque_frac))
    for sid in (16, 17):
        s = bus.servos[sid]
        assert s.regs[F.REG_MAX_TORQUE] == v and s.torque_limit == v and s.regs[F.REG_LOCK] == 1
    stall = S.servo.stall_kgcm * 9.80665 / 100
    assert S.pinion_stress_mpa(S.max_torque_frac * stall) <= S.gear_allow_mpa + 1e-6
    assert S.pinion_stress_mpa(stall) > S.gear_allow_mpa          # without the cap the teeth would be overloaded


def test_tendon_torque_cap_written_to_every_capstan_servo():
    from phonehand.model.params import TENDON_TORQUE_FRAC
    from phonehand.motion.tendon import SERVO_IDS
    sids = sorted(v for k, v in SERVO_IDS.items() if v <= 15 and k != "wrist_b")
    assert len(sids) == 13                       # 14 forearm servos, wrist_b drives a pushrod
    bus = F.MockBus({sid: F.ServoModel() for sid in sids})
    bus.configure_tendons()
    v = int(round(1000 * TENDON_TORQUE_FRAC))
    for sid in sids:
        s = bus.servos[sid]
        assert s.regs[F.REG_MAX_TORQUE] == v and s.torque_limit == v and s.regs[F.REG_LOCK] == 1
