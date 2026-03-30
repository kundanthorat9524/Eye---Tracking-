import collections
import numpy as np

class PointSmoother:
    """
    Applies a simple moving average to smooth out 2D points over time.
    This reduces jitter in eye tracking landmarks.
    """
    def __init__(self, history_length=5):
        self.history_length = history_length
        self.history = collections.deque(maxlen=history_length)

    def update(self, point):
        """
        Add a new point to the history and return the smoothed value.
        point: tuple or list (x, y)
        """
        if point is None:
            # Clear history so stale positions don't corrupt smoothing when face reappears
            self.history.clear()
            return None
            
        self.history.append(point)
        # Calculate moving average
        avg_x = int(np.mean([p[0] for p in self.history]))
        avg_y = int(np.mean([p[1] for p in self.history]))
        return (avg_x, avg_y)

def calculate_distance(p1, p2):
    """Calculate euclidean distance between two points."""
    return np.linalg.norm(np.array(p1) - np.array(p2))
