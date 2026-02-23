import numpy as np

class PageHinkley:
    def __init__(self, delta=0.005, lambda_=50, alpha=0.999):
        self.delta = delta
        self.lambda_ = lambda_
        self.alpha = alpha
        self.mean = 0
        self.cumulative_sum = 0
        self.min_cum_sum = 0

    def update(self, value):
        self.mean = self.alpha * self.mean + (1 - self.alpha) * value
        self.cumulative_sum += value - self.mean - self.delta
        self.min_cum_sum = min(self.min_cum_sum, self.cumulative_sum)

        if self.cumulative_sum - self.min_cum_sum > self.lambda_:
            self.reset()
            return True
        return False

    def reset(self):
        self.mean = 0
        self.cumulative_sum = 0
        self.min_cum_sum = 0


class ADWIN:
    def __init__(self, window_size=100, threshold=0.02):
        self.window_size = window_size
        self.threshold = threshold
        self.window = []

    def update(self, value):
        self.window.append(value)

        if len(self.window) > self.window_size:
            self.window.pop(0)

        if len(self.window) < self.window_size:
            return False

        first = self.window[:self.window_size // 2]
        second = self.window[self.window_size // 2:]

        if abs(np.mean(first) - np.mean(second)) > self.threshold:
            self.window = []
            return True

        return False


class DriftMonitor:
    def __init__(self):
        self.adwin = ADWIN()
        self.ph = PageHinkley()

    def update(self, value):
        drift1 = self.adwin.update(value)
        drift2 = self.ph.update(value)

        return drift1 or drift2