"""
core.py - THE ALGORITHM ENGINE  (CPSC 335 Final Project)

This is the file you complete. Every project option (GridRestore, ShipSmart,
BloodLink) uses these SAME functions, so the app works as soon as they do.

    Part 1  build_index                      hash table + duplicate check
    Part 2  merge_sort, lower_bound          divide & conquer sort, binary search
    Part 3  MinHeap                          priority queue
    Part 4  greedy_select                    greedy algorithm
    Part 5  dp_select                        dynamic programming (0/1 knapsack)
    Part 6  bfs_reachable, dijkstra, mst_kruskal   graph algorithms
    Part 7  kmp_search                       string matching
    Part 8  tour_brute_force, tour_heuristic an NP-hard problem (TSP)

RULES (checked by check_project.py):
  * Write the algorithms yourself. Inside this file do NOT use:
    sorted(), .sort(), heapq, bisect, str.find(), str.index(), str.count(), re.
  * dict, set, list, collections.deque and itertools.permutations ARE allowed.
  * Do not change any function name or its inputs/outputs. The app and the
    tests depend on them.

Delete each `raise NotImplementedError(...)` line when you write that function.
Run  python check_project.py  to see which parts pass.
"""

from collections import deque
from itertools import permutations
import time


# =====================================================================
# PART 1 - Hash table lookup                              (Weeks 2, 11)
# =====================================================================
def build_index(records, key):
    """Index records by record[key] and find duplicate keys.

    records : list of dicts, e.g. [{"id": "A", ...}, {"id": "B", ...}]
    key     : the field to index by, e.g. "id"

    Return (index, duplicates)
      index      : dict  key value -> record   (keep the FIRST record seen)
      duplicates : list of key values seen more than once, in the order found

    Example: records with ids A, B, A  ->  ({"A": ..., "B": ...}, ["A"])
    Target: expected O(n) time.
    """
    index = {}             # key value -> the FIRST record that had that key
    duplicates = []        # key values seen more than once, in the order found
    already_reported = set()   # keys already in `duplicates` (so each is listed once)

    # One pass over the records: each dict/set lookup is O(1) on average,
    # so the whole loop is O(n).
    for record in records:
        k = record[key]
        if k not in index:
            index[k] = record          # first time we see this key: store it
        elif k not in already_reported:
            # Key is already in the index, so this record is a repeat.
            # Report the key only the first time we catch it being repeated,
            # so A, A, A gives ["A"] and not ["A", "A"].
            duplicates.append(k)
            already_reported.add(k)
        # (Later copies are ignored: the index keeps the first record.)

    return index, duplicates


# =====================================================================
# PART 2 - Merge sort and binary search                        (Week 4)
# =====================================================================
def merge_sort(items, key=lambda x: x):
    """Return a NEW list with the items sorted by key(item), smallest first.

    Must be STABLE: items with equal keys keep their original order.
    Steps: 1) a list of 0 or 1 items is already sorted
           2) split in half and merge_sort each half (recursion)
           3) merge the two sorted halves: repeatedly take the smaller front item
              (when the keys are equal, take from the LEFT half -> stable)
    Target: O(n log n).
    """
    # Base case: a list with 0 or 1 items is already sorted.
    # Return a COPY so the caller's original list is never changed.
    if len(items) <= 1:
        return list(items)

    # Divide: split the list into a left half and a right half.
    middle = len(items) // 2
    left = merge_sort(items[:middle], key)    # sort the left half (recursion)
    right = merge_sort(items[middle:], key)   # sort the right half (recursion)

    # Combine (merge): both halves are sorted, so only their FRONT items
    # need to be compared. i walks the left half, j walks the right half.
    merged = []
    i = 0
    j = 0
    while i < len(left) and j < len(right):
        # "<=" (not "<") is what makes the sort STABLE: on a tie we take
        # from the LEFT half, which held the item that came first originally.
        if key(left[i]) <= key(right[j]):
            merged.append(left[i])
            i += 1
        else:
            merged.append(right[j])
            j += 1

    # One half ran out; the leftovers of the other half are already sorted
    # and all >= what we've taken, so just append them.
    merged.extend(left[i:])
    merged.extend(right[j:])
    return merged


def lower_bound(sorted_items, target, key=lambda x: x):
    """Binary search on a list already sorted by key.

    Return the FIRST index i where key(sorted_items[i]) >= target.
    If every item is smaller than target, return len(sorted_items).

    Example: [1, 3, 3, 5, 9] with target 3 -> 1,  target 4 -> 3,  target 10 -> 5
    Target: O(log n).  Keep two pointers lo, hi and halve the range each step.
    """
    # Search window is [lo, hi): lo is inclusive, hi is exclusive.
    # The answer is always somewhere in lo..hi (hi = len means "none found").
    lo = 0
    hi = len(sorted_items)

    while lo < hi:
        mid = (lo + hi) // 2   # look at the middle of the window
        if key(sorted_items[mid]) < target:
            # Middle is too small, so the answer must be to its RIGHT.
            lo = mid + 1
        else:
            # Middle is >= target: it MIGHT be the first one, so keep it
            # in the window (hi = mid, not mid - 1) and look to the left.
            hi = mid

    # Window is empty (lo == hi): that index is the first item >= target.
    return lo


# =====================================================================
# PART 3 - Priority queue (binary min-heap)                    (Week 11)
# =====================================================================
class MinHeap:
    """A binary min-heap of (priority, item) pairs stored in a Python list.

    The SMALLEST priority comes out first. Priorities may be numbers or tuples.
    When two priorities are equal, the item pushed FIRST comes out first.
    Hint: store entries as (priority, counter, item) and compare (priority, counter).

    For index i: parent = (i - 1) // 2, children = 2*i + 1 and 2*i + 2.
    """

    def __init__(self):
        self._a = []          # the heap array
        self._count = 0       # insertion counter for tie-breaking

    def __len__(self):
        return len(self._a)

    def push(self, priority, item):
        """Add an item. Append at the end, then 'bubble up'. O(log n)."""
        # Each entry is (priority, counter, item). The counter goes up by 1
        # on every push, so no two entries ever have the same counter.
        entry = (priority, self._count, item)
        self._count += 1
        self._a.append(entry)              # put it in the next free slot (the end)
        self._bubble_up(len(self._a) - 1)  # then fix the heap order upward

    def _less(self, i, j):
        """Helper: True if the entry at index i should come out BEFORE index j."""
        # Compare priority first; on a tie, the smaller counter (pushed
        # earlier) wins. We never compare the items themselves, because they
        # might be dicts or other things Python cannot order.
        pi, ci, _ = self._a[i]
        pj, cj, _ = self._a[j]
        if pi != pj:
            return pi < pj
        return ci < cj

    def _bubble_up(self, i):
        """Helper: move the entry at index i up until its parent is not larger."""
        while i > 0:
            parent = (i - 1) // 2
            if self._less(i, parent):
                # Child is more urgent than its parent: swap them and keep going.
                self._a[i], self._a[parent] = self._a[parent], self._a[i]
                i = parent
            else:
                break   # heap order holds, so we are done

    def _bubble_down(self, i):
        """Helper: move the entry at index i down until both children are not smaller."""
        size = len(self._a)
        while True:
            left = 2 * i + 1
            right = 2 * i + 2
            smallest = i   # assume i is already in the right place

            # Find which of (i, left child, right child) should be on top.
            if left < size and self._less(left, smallest):
                smallest = left
            if right < size and self._less(right, smallest):
                smallest = right

            if smallest == i:
                break   # i is smaller than both children, so we are done
            self._a[i], self._a[smallest] = self._a[smallest], self._a[i]
            i = smallest   # continue from where the entry moved to

    def peek(self):
        """Return (priority, item) with the smallest priority without removing it.
        Raise IndexError if the heap is empty. O(1)."""
        if not self._a:
            raise IndexError("peek from an empty heap")
        # The smallest entry is always at index 0 (the root).
        priority, _, item = self._a[0]
        return (priority, item)

    def pop(self):
        """Remove and return (priority, item) with the smallest priority.
        Move the last entry to the top, then 'bubble down'.
        Raise IndexError if the heap is empty. O(log n)."""
        if not self._a:
            raise IndexError("pop from an empty heap")

        priority, _, item = self._a[0]   # the answer is the root

        last = self._a.pop()             # remove the last entry from the array
        if self._a:
            # Heap still has entries: put the old last entry at the root
            # (filling the hole), then push it down to its correct place.
            self._a[0] = last
            self._bubble_down(0)
        # (If the heap is now empty, the root WAS the last entry; nothing to fix.)

        return (priority, item)


# =====================================================================
# PART 4 - Greedy                                               (Week 5)
# =====================================================================
def greedy_select(items, capacity):
    """Greedy choice: best value per unit of weight first.

    items    : list of dicts {"id": ..., "weight": positive int, "value": number}
    capacity : int, the most total weight you may take

    1) order the items by value / weight, highest first (use YOUR merge_sort;
       equal ratios keep their original order)
    2) walk that order and take every item that still fits

    Return (chosen_ids, total_value, total_weight), chosen_ids in the order taken.
    Target: O(n log n).
    """
    # Decorate each item so merge_sort can key on the value/weight ratio alone.
    # merge_sort is stable, so items with equal ratios keep their original order.
    decorated = [(-item["value"] / item["weight"], item) for item in items]
    ordered = merge_sort(decorated, key=lambda pair: pair[0])

    chosen_ids = []
    total_value = 0
    total_weight = 0
    remaining = capacity          # capacity still free

    for _, item in ordered:
        if item["weight"] <= remaining:
            # It still fits: take it and shrink what is left.
            chosen_ids.append(item["id"])
            total_value += item["value"]
            total_weight += item["weight"]
            remaining -= item["weight"]

    return chosen_ids, total_value, total_weight


# =====================================================================
# PART 5 - Dynamic programming: 0/1 knapsack                (Weeks 6-7)
# =====================================================================
def dp_select(items, capacity):
    """Same input and output as greedy_select, but always the BEST total value.

    Table: best[i][c] = best value using only the first i items with capacity c
      best[0][c] = 0
      best[i][c] = best[i-1][c]                                  (skip item i)
                   or best[i-1][c - w] + v   if w <= c           (take item i)
    Then walk back from best[n][capacity] to find which items were taken.

    Return (chosen_ids, total_value, total_weight). chosen_ids in the same order
    as the items list. Target: O(n * capacity) time.
    """
    n = len(items)
    # best[i][c] = best value using only the first i items with capacity c.
    # Row 0 is all zeros: no items means no value at any capacity.
    best = [[0] * (capacity + 1) for _ in range(n + 1)]

    for i in range(1, n + 1):
        weight = items[i - 1]["weight"]
        value = items[i - 1]["value"]
        row = best[i]
        above = best[i - 1]           # the row for "items 0..i-2"
        for c in range(capacity + 1):
            skip = above[c]           # leave item i out
            if weight <= c:
                take = above[c - weight] + value   # add item i, pay its weight
                # Keep whichever is better. `>` (not `>=`) means a tie prefers
                # the skip, which keeps the final walk-back unambiguous.
                row[c] = take if take > skip else skip
            else:
                row[c] = skip         # item i does not fit at all

    # Walk back from best[n][capacity]: the answer changed between row i and
    # row i-1 exactly when item i was taken.
    taken = [False] * n
    c = capacity
    for i in range(n, 0, -1):
        if best[i][c] != best[i - 1][c]:
            taken[i - 1] = True
            c -= items[i - 1]["weight"]   # item i used up its weight

    # Report in the order of the items list, not the walk-back order.
    chosen_ids = [items[i]["id"] for i in range(n) if taken[i]]
    total_value = best[n][capacity]
    total_weight = sum(items[i]["weight"] for i in range(n) if taken[i])
    return chosen_ids, total_value, total_weight


# =====================================================================
# PART 6 - Graphs                                           (Weeks 9-10)
# graph format: dict  node -> list of (neighbor, weight), undirected
# =====================================================================
def bfs_reachable(graph, start, blocked_edge=None):
    """Breadth-first search from start.

    blocked_edge : None, or a pair (u, v) that may NOT be used in either
                   direction (for example a broken line or a closed road).

    Return a dict  node -> number of hops from start  for every reachable node
    (start itself has 0). Use collections.deque as the queue. Target: O(V + E).
    """
    # Pull the blocked edge apart once, outside the loop.
    if blocked_edge is None:
        blocked_u = blocked_v = None
    else:
        blocked_u, blocked_v = blocked_edge

    hops = {start: 0}                 # also serves as the "visited" set
    queue = deque([start])

    while queue:
        node = queue.popleft()        # FIFO -> breadth first
        for neighbor, _weight in graph.get(node, []):
            # The graph is undirected, so every edge is stored twice; refuse
            # the blocked edge in BOTH directions.
            if blocked_u is not None and (
                (node == blocked_u and neighbor == blocked_v)
                or (node == blocked_v and neighbor == blocked_u)
            ):
                continue
            if neighbor not in hops:  # first time we reach it -> shortest hops
                hops[neighbor] = hops[node] + 1
                queue.append(neighbor)

    return hops


def dijkstra(graph, start):
    """Shortest paths from start (all weights >= 0). Use YOUR MinHeap.

    Return (dist, prev)
      dist[node] : length of the shortest path from start
      prev[node] : the node just before it on that path (prev[start] = None)
    Only reachable nodes appear in dist and prev. Target: O((V + E) log V).
    """
    dist = {start: 0}                 # best known distance so far
    prev = {start: None}              # where we came from on that best path
    settled = set()                   # nodes whose distance is now final

    heap = MinHeap()                  # priority = distance, item = node
    heap.push(0, start)

    while len(heap) > 0:
        d, node = heap.pop()
        if node in settled:
            # A shorter route was found after this entry was pushed, so this
            # is a stale copy. Skip it.
            continue
        settled.add(node)
        dist[node] = d                # popped smallest = final (weights >= 0)

        for neighbor, weight in graph.get(node, []):
            if neighbor in settled:
                continue              # already final, cannot be improved
            new_dist = d + weight
            if neighbor not in dist or new_dist < dist[neighbor]:
                dist[neighbor] = new_dist    # found a better route
                prev[neighbor] = node
                heap.push(new_dist, neighbor)

    return dist, prev


def path_to(prev, target):
    """GIVEN (do not change). Rebuild the path start -> target from prev."""
    if target not in prev:
        return []
    path = []
    while target is not None:
        path.append(target)
        target = prev[target]
    path.reverse()
    return path


def mst_kruskal(nodes, edges):
    """Minimum spanning tree with Kruskal's algorithm + union-find.

    nodes : list of node ids
    edges : list of (u, v, cost)

    Sort the edges by cost (YOUR merge_sort), then add each edge whose ends are
    in different components. Return (tree_edges, total_cost), tree_edges as
    (u, v, cost) in the order added. Target: O(E log E).
    """
    # Sort the edges cheapest first, using OUR merge_sort (the rules forbid
    # sorted()). Each edge is decorated with its cost so the key is simple.
    decorated = [(edge[2], edge) for edge in edges]
    ordered = merge_sort(decorated, key=lambda pair: pair[0])

    # Union-find: parent[n] is n's parent, and a root is its own parent.
    # Every node starts alone in its own component.
    parent = {node: node for node in nodes}
    rank = {node: 0 for node in nodes}

    def find(node):
        """Root of node's component, flattening the path as we go."""
        root = node
        while parent[root] != root:
            root = parent[root]
        # Path compression: point every node we walked through straight at
        # the root, so later lookups are nearly O(1).
        while parent[node] != root:
            parent[node], node = root, parent[node]
        return root

    tree_edges = []
    total_cost = 0

    for _cost, (u, v, cost) in ordered:
        root_u = find(u)
        root_v = find(v)
        if root_u == root_v:
            continue                  # same component -> edge would make a cycle

        # Union by rank: hang the shallower tree under the deeper one.
        if rank[root_u] < rank[root_v]:
            root_u, root_v = root_v, root_u
        parent[root_v] = root_u
        if rank[root_u] == rank[root_v]:
            rank[root_u] += 1

        tree_edges.append((u, v, cost))
        total_cost += cost

    # A disconnected graph gives a spanning forest: fewer than len(nodes)-1
    # edges, and that is the correct answer.
    return tree_edges, total_cost


# =====================================================================
# PART 7 - String matching                                     (Week 12)
# =====================================================================
def kmp_search(text, pattern):
    """Knuth-Morris-Pratt. Return a list of EVERY start index where pattern
    occurs in text, overlapping matches included. Empty pattern -> [].

    Example: kmp_search("aaaa", "aa") -> [0, 1, 2]
    1) build the failure table: fail[i] = length of the longest proper prefix of
       pattern[:i+1] that is also a suffix of it
    2) scan the text once, never moving backwards in the text
    Target: O(n + m).  Do not use str.find, str.index, `in` on strings, or re.
    """
    m = len(pattern)
    if m == 0:
        return []   # an empty pattern matches nothing, per the spec

    # ---- Step 1: build the failure table ----------------------------
    # fail[i] = length of the longest proper prefix of pattern[:i+1] that is
    # ALSO a suffix of it. Example: "abab" -> [0, 0, 1, 2].
    # It tells us how much of the pattern we can keep after a mismatch.
    fail = [0] * m
    k = 0   # length of the current matched prefix (also the next index to compare)
    for i in range(1, m):
        # Mismatch: fall back to the next-shorter prefix that is also a
        # suffix, and retry. k only moves backward via the table.
        while k > 0 and pattern[i] != pattern[k]:
            k = fail[k - 1]
        if pattern[i] == pattern[k]:
            k += 1          # the prefix we are tracking grew by one
        fail[i] = k

    # ---- Step 2: scan the text once ---------------------------------
    matches = []
    k = 0   # how many pattern characters are currently matched
    for i in range(len(text)):   # i never moves backward in the text
        # Mismatch: instead of restarting, reuse what we already matched
        # by falling back to the longest prefix that can still be valid.
        while k > 0 and text[i] != pattern[k]:
            k = fail[k - 1]
        if text[i] == pattern[k]:
            k += 1          # one more pattern character matched

        if k == m:
            # The whole pattern matched and ends at text index i.
            matches.append(i - m + 1)
            # Fall back (do NOT reset to 0) so overlapping matches are found,
            # e.g. "aa" in "aaaa" -> 0, 1, 2.
            k = fail[k - 1]

    return matches


# =====================================================================
# PART 8 - An NP-hard problem: the shortest tour (TSP)          (Week 14)
# dist format: dist[a][b] = travel cost from place a to place b
# =====================================================================
def tour_cost(order, dist):
    """GIVEN (do not change). Cost of order[0] -> ... -> order[-1] -> order[0]."""
    return sum(dist[order[i]][order[(i + 1) % len(order)]] for i in range(len(order)))


def tour_brute_force(start, stops, dist):
    """EXACT answer: try every order of the stops (itertools.permutations).

    Each tour begins at start, visits every stop once, and returns to start.
    Return (order, cost) where order is a list beginning with start
    (do not repeat start at the end). If stops is empty return ([start], 0).
    Target: O(n!) - only for about 9 stops or fewer.
    """
    # No stops: the tour is just staying at the start, which costs nothing.
    if len(stops) == 0:
        return [start], 0

    best_order = None
    best_cost = None

    # permutations(stops) yields every possible visiting order of the stops
    # (n! of them). We prepend start to each one and price the whole round trip.
    for perm in permutations(stops):
        order = [start] + list(perm)
        cost = tour_cost(order, dist)   # start -> ... -> last -> back to start
        # Strict "<" keeps the FIRST best tour found if there is a tie.
        if best_cost is None or cost < best_cost:
            best_cost = cost
            best_order = order

    return best_order, best_cost


def tour_heuristic(start, stops, dist):
    """FAST answer: nearest neighbor, then 2-opt improvement.

    1) nearest neighbor: from start, always go to the closest unvisited stop
    2) 2-opt: try reversing every segment order[i..j] (i >= 1, so start stays
       first); keep a reversal if it makes the tour shorter; repeat until no
       reversal helps
    Return (order, cost) in the same format as tour_brute_force.
    """
    if len(stops) == 0:
        return [start], 0

    # ---- Step 1: nearest neighbor ------------------------------------
    # From the current place, always travel to the closest unvisited stop.
    order = [start]
    unvisited = list(stops)
    current = start
    while unvisited:
        nearest = unvisited[0]
        for stop in unvisited:
            # Strict "<" -> on a tie the earlier stop in the list wins.
            if dist[current][stop] < dist[current][nearest]:
                nearest = stop
        order.append(nearest)
        unvisited.remove(nearest)   # list.remove is allowed (it is not a string search)
        current = nearest

    best_cost = tour_cost(order, dist)

    # ---- Step 2: 2-opt improvement -----------------------------------
    # Try reversing every segment order[i..j]. i starts at 1 so that start
    # (index 0) always stays first. Keep a reversal only if the tour gets
    # strictly shorter, and repeat until a full pass finds no improvement.
    improved = True
    while improved:
        improved = False
        for i in range(1, len(order) - 1):
            for j in range(i + 1, len(order)):
                # Same tour, but with the segment i..j flipped around.
                candidate = order[:i] + order[i:j + 1][::-1] + order[j + 1:]
                cost = tour_cost(candidate, dist)
                if cost < best_cost:
                    order = candidate
                    best_cost = cost
                    improved = True   # something changed, so scan again

    return order, best_cost


# =====================================================================
# GIVEN - timing helper for the speed report               (Weeks 3, 13)
# =====================================================================
def time_it(func, *args, repeat=3):
    """GIVEN (do not change). Best wall-clock time in seconds over `repeat` runs."""
    best = None
    for _ in range(repeat):
        t0 = time.perf_counter()
        func(*args)
        t = time.perf_counter() - t0
        best = t if best is None or t < best else best
    return best
