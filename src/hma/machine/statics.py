"""ZX120 lift ratings at maximum reach, by height in metres: radius in metres, then front and side
ratings in kg. A star marks a hydraulic limit (KA-EN200ID p. 7, 2.52 m arm, no bucket)."""

MAX_REACH = {
    4.5: (6.32, "*2310", "1920"), 3.0: (6.86, "*2300", "1640"), 1.5: (7.04, "2250", "1530"),
    0.0: (6.89, "2290", "1550"), -1.5: (6.39, "2540", "1710"), -3.0: (5.43, "3240", "2170"),
}
