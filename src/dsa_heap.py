"""
DSA Heap Module (Implemented from scratch)
------------------------------------------
Provides:
1. Signal Strength (RSSI) calculation via log-distance path loss model.
2. Max-Heap data structure from scratch for beacon selection.
3. Priority-based selection of the top-k beacons with strongest signals.
"""

import math
from typing import List, Tuple, Any, Optional, Dict


def calculate_rssi(distance: float, p0: float = -40.0, path_loss_exp: float = 2.5, noise: float = 0.0) -> float:
    """
    Computes Received Signal Strength Indicator (RSSI in dBm) using Log-Distance Path Loss model:
    RSSI(d) = P0 - 10 * n * log10(d / d0) + noise
    
    Parameters:
      distance: Distance in meters (clamped to at least 0.1m)
      p0: Signal strength at 1 meter (typically -40 dBm for Wi-Fi/BLE)
      path_loss_exp: Environment exponent (2.0 in free space, 2.5 - 3.5 indoors)
      noise: Environmental fading noise (in dB)
    """
    d = max(distance, 0.1)
    rssi = p0 - 10.0 * path_loss_exp * math.log10(d) + noise
    return round(rssi, 2)


class MaxHeap:
    """
    Max-Heap data structure implemented from scratch.
    Elements are stored as tuples: (priority, item_id, data)
    Where higher priority (e.g. RSSI closer to 0 dBm) floats to the top.
    """
    def __init__(self):
        self.heap: List[Tuple[float, Any]] = []

    def _parent(self, i: int) -> int:
        return (i - 1) // 2

    def _left(self, i: int) -> int:
        return 2 * i + 1

    def _right(self, i: int) -> int:
        return 2 * i + 2

    def _sift_up(self, i: int) -> None:
        parent = self._parent(i)
        while i > 0 and self.heap[i][0] > self.heap[parent][0]:
            self.heap[i], self.heap[parent] = self.heap[parent], self.heap[i]
            i = parent
            parent = self._parent(i)

    def _sift_down(self, i: int) -> None:
        max_idx = i
        n = len(self.heap)
        left = self._left(i)
        right = self._right(i)

        if left < n and self.heap[left][0] > self.heap[max_idx][0]:
            max_idx = left

        if right < n and self.heap[right][0] > self.heap[max_idx][0]:
            max_idx = right

        if i != max_idx:
            self.heap[i], self.heap[max_idx] = self.heap[max_idx], self.heap[i]
            self._sift_down(max_idx)

    def push(self, priority: float, data: Any) -> None:
        """Inserts an element into the heap with given priority."""
        self.heap.append((priority, data))
        self._sift_up(len(self.heap) - 1)

    def pop(self) -> Tuple[float, Any]:
        """Extracts and returns the element with maximum priority."""
        if not self.heap:
            raise IndexError("pop from empty MaxHeap")
        max_item = self.heap[0]
        last_item = self.heap.pop()
        if self.heap:
            self.heap[0] = last_item
            self._sift_down(0)
        return max_item

    def peek(self) -> Optional[Tuple[float, Any]]:
        """Returns maximum priority element without removing it."""
        return self.heap[0] if self.heap else None

    def build_heap(self, items: List[Tuple[float, Any]]) -> None:
        """Builds heap in O(N) linear time."""
        self.heap = list(items)
        for i in range(len(self.heap) // 2 - 1, -1, -1):
            self._sift_down(i)

    def size(self) -> int:
        return len(self.heap)

    def is_empty(self) -> bool:
        return len(self.heap) == 0


def select_top_k_beacons_heap(
    beacon_records: List[Dict[str, Any]], 
    k: int
) -> List[Dict[str, Any]]:
    """
    Selects top-k beacons with strongest signal (highest RSSI) using MaxHeap.
    Time complexity: O(N) to build heap + O(k log N) to extract top k.
    
    beacon_records is expected to contain:
      - 'id': beacon identifier
      - 'coords': (x, y)
      - 'signal_strength': float (RSSI in dBm)
      - 'measured_distance': float
    """
    if k > len(beacon_records):
        raise ValueError(f"Requested k={k} is greater than available beacons={len(beacon_records)}")
    if k < 3:
        raise ValueError(f"At least 3 beacons are needed for 2D position estimate (requested {k})")

    heap = MaxHeap()
    for b in beacon_records:
        heap.push(b["signal_strength"], b)

    top_k = []
    for _ in range(k):
        priority, beacon = heap.pop()
        top_k.append(beacon)

    return top_k


def sort_beacons_by_signal(
    beacon_records: List[Dict[str, Any]]
) -> List[Dict[str, Any]]:
    """
    Sorts all beacons in descending order of signal strength (highest RSSI first).
    Demonstrates comparison against traditional sorting O(N log N).
    """
    return sorted(beacon_records, key=lambda b: b["signal_strength"], reverse=True)
