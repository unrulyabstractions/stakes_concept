"""A hard dollar cap on paid model calls, checked before each call."""

import threading


class BudgetExceeded(RuntimeError):
    """Raised before a call whose worst-case cost would take spending past the cap."""


class Budget:
    """Dollars spent against a hard cap. Each call reserves its worst case first, then settles."""

    def __init__(self, cap_usd):
        self.cap_usd = float(cap_usd)
        self.spent_usd = 0.0
        self.reserved_usd = 0.0
        self._lock = threading.Lock()

    def reserve(self, usd):
        """Hold usd for a call about to be made; raise BudgetExceeded if it could pass the cap."""
        with self._lock:
            if self.spent_usd + self.reserved_usd + usd > self.cap_usd:
                raise BudgetExceeded(
                    f'a call of up to ${usd:.4f} would pass the ${self.cap_usd:.2f} cap '
                    f'(spent ${self.spent_usd:.4f}, in flight ${self.reserved_usd:.4f})'
                )
            self.reserved_usd += usd

    def settle(self, reserved_usd, actual_usd):
        """Release a reservation and record what the call actually cost."""
        with self._lock:
            self.reserved_usd -= reserved_usd
            self.spent_usd += actual_usd

    def __repr__(self):
        return f'Budget(cap=${self.cap_usd:.2f}, spent=${self.spent_usd:.4f})'
