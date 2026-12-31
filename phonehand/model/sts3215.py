"""Real shape of the Feetech STS3215 (datasheet p. 6-7, and the vendor-shape model SO-ARM100 uses).

Depths are measured along the output shaft from the horn's outer face, going into the servo.  `a` runs along the
case from the shaft toward its far end, `b` across it.  Both faces carry an M3-threaded horn; the two bus sockets
are on the rear, so the plugs need room behind the case.
"""
SHAFT_OFF = 12.5                  # shaft from the case centre, along the length
L, W = 45.4, 24.8                 # the case (45.23 x 24.73 nominal)
NEAR, FAR = L / 2 - SHAFT_OFF, L / 2 + SHAFT_OFF      # case ends from the shaft: 10.2, 35.2

HORN_D, HORN_T = 19.95, 2.5       # horn disc; 4 x M3 threads on PCD 14, right through
HORN_PCD = 14.0
HORN_HUB = (9.0, 4.5)             # hub diameter, depth of its rear end
SCREW_HEAD = (5.6, 2.0)           # centre screw M3 x 6: head diameter, height above the horn's face (1.5 in the model)
SPLINE_D, SPLINE = 5.9, 0.9       # bare spline: the shaft's end without the horn

PLATE = 1.7                       # label plate: a 8.7 .. 34.6, |b| < 7
PLATE_A, PLATE_HB = (8.7, 34.7), 7.05
TABS = 2.8                        # the face around it, with the case screws
TABS_A = 5.5                      # this face starts here ...
RELIEF_R = 11.4                   # ... and outside this radius around the shaft
FRONT_LOW = 4.3                   # the case around the shaft
FRONT_HOLES = ((8.3, 10.25), (29.0, 10.25))           # (a, +-b): 1.5 mm holes for M2 self-tapping screws
REAR_LOW = 33.1
REAR_TABS = 34.6
REAR_HOLES = ((8.3, 10.25), (32.8, 10.25))
REAR_PLATE = 36.4                 # a 18.3 .. 30.6, |b| < 9.2
REAR_PLATE_A, REAR_PLATE_HB = (18.2, 30.7), 9.25
POST_D, POST = 6.0, 37.1          # the rear horn turns on this post
REAR_HORN = (34.3, 36.4)          # the (optional) rear horn's disc

PLUG_A, PLUG_HB = (11.0, 17.6), 9.2                   # two 3-pin plugs (Molex 5264 type) side by side
PINS = 38.1
PLUG_BACK = 41.5                  # the plugs' rear end
PLUG_WIRES = 44.0                 # the wires have turned sideways here
