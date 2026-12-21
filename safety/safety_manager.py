from safety.nogo_zone import Decision, NoGoZoneBlocker
from safety.stuck_detector import StuckDetector


class SafetyManager:
    def __init__(self, prefs):
        self.blocker = NoGoZoneBlocker(prefs)
        self.detector = StuckDetector(
            prefs.interval,
            prefs.threshold,
            prefs.pixel,
            [prefs.map_roi, prefs.icon_roi],
        )
        self.attempts = 0

    def check(self, rgb, now, moving):
        decision = self.blocker.check(rgb)
        if not decision.allowed:
            self.detector.reset()
            return decision
        if self.detector.update(rgb, now, moving):
            self.attempts += 1
            self.detector.reset()
            return Decision(
                "STUCK",
                f"Kẹt lần {self.attempts}",
                decision.position,
                decision.clearance,
            )
        if self.detector.ratio is not None:
            self.attempts = 0
        return decision
