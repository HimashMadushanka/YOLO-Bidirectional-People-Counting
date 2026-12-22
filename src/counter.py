class EdgeCounter:
    """Estimate entries and exits at the edges of a video frame."""

    def __init__(self, edge_margin=45, missing_frames=30):
        if edge_margin < 1 or missing_frames < 1:
            raise ValueError("edge_margin and missing_frames must be positive")
        self.edge_margin = edge_margin
        self.missing_frames = missing_frames
        self.people = {}
        self.in_count = 0
        self.out_count = 0
        self.events = []

    def at_edge(self, box, width, height):
        x1, y1, x2, y2 = box
        margin = self.edge_margin
        return x1 <= margin or y1 <= margin or x2 >= width - margin or y2 >= height - margin

    @staticmethod
    def edge_distance(box, width, height):
        x1, y1, x2, y2 = box
        return min(x1, y1, width - x2, height - y2)

    def update(self, track_id, box, frame_number, frame_shape):
        height, width = frame_shape[:2]
        box = tuple(map(int, box))
        state = self.people.get(track_id)
        at_edge = self.at_edge(box, width, height)
        distance = self.edge_distance(box, width, height)
        if state is None:
            status = "IN" if at_edge else "UNKNOWN"
            self.people[track_id] = {
                "box": box,
                "last": frame_number,
                "status": status,
                "edge_distance": distance,
            }
            if at_edge:
                self.in_count += 1
                self.events.append({"Track_ID": track_id, "Frame": frame_number, "Direction": "IN"})
            return

        moving_toward_edge = distance < state["edge_distance"] - 2
        if at_edge and (state["status"] == "UNKNOWN" or moving_toward_edge):
            state["status"] = "OUT"
        state.update(box=box, last=frame_number, edge_distance=distance)

    def cleanup(self, active_ids, frame_number, frame_shape):
        """Count a departure after an edge-visible track has disappeared."""
        height, width = frame_shape[:2]
        active = set(active_ids)
        for track_id, state in list(self.people.items()):
            if track_id in active or frame_number - state["last"] < self.missing_frames:
                continue
            if state["status"] == "OUT" and self.at_edge(state["box"], width, height):
                self.out_count += 1
                self.events.append({"Track_ID": track_id, "Frame": state["last"], "Direction": "OUT"})
            del self.people[track_id]
