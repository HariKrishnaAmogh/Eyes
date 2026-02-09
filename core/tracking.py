import numpy as np

class CentroidTracker:
    def __init__(self, max_disappeared=50):
        # next unique object ID
        self.next_object_id = 0
        # dict of object_id -> centroid
        self.objects = {}
        # how many frames an object has disappeared
        self.disappeared = {}
        self.max_disappeared = max_disappeared

    def register(self, centroid):
        self.objects[self.next_object_id] = centroid
        self.disappeared[self.next_object_id] = 0
        self.next_object_id += 1

    def deregister(self, object_id):
        del self.objects[object_id]
        del self.disappeared[object_id]

    def update(self, rects):
        # No detections
        if len(rects) == 0:
            for object_id in list(self.disappeared.keys()):
                self.disappeared[object_id] += 1
                if self.disappeared[object_id] > self.max_disappeared:
                    self.deregister(object_id)
            return self.objects

        # compute centroids
        input_centroids = np.zeros((len(rects), 2), dtype="int")
        for (i, (x, y, w, h)) in enumerate(rects):
            cX = int(x + w / 2)
            cY = int(y + h / 2)
            input_centroids[i] = (cX, cY)

        # if no existing objects, register all
        if len(self.objects) == 0:
            for c in input_centroids:
                self.register(c)
        else:
            # match existing objects to new centroids
            object_ids = list(self.objects.keys())
            object_centroids = list(self.objects.values())

            # compute distance matrix
            D = np.linalg.norm(np.array(object_centroids)[:, np.newaxis] - input_centroids, axis=2)

            rows = D.min(axis=1).argsort()
            cols = D.argmin(axis=1)[rows]

            assigned_rows = set()
            assigned_cols = set()

            for (row, col) in zip(rows, cols):
                if row in assigned_rows or col in assigned_cols:
                    continue
                object_id = object_ids[row]
                self.objects[object_id] = input_centroids[col]
                self.disappeared[object_id] = 0
                assigned_rows.add(row)
                assigned_cols.add(col)

            # check for unassigned objects
            for row in set(range(D.shape[0])) - assigned_rows:
                object_id = object_ids[row]
                self.disappeared[object_id] += 1
                if self.disappeared[object_id] > self.max_disappeared:
                    self.deregister(object_id)

            # check for unassigned new centroids
            for col in set(range(D.shape[1])) - assigned_cols:
                self.register(input_centroids[col])

        return self.objects
