class PeopleCounter:
    """Count track arrivals and departures at any edge of the video frame."""

    def __init__(self, line_y=None, hysteresis=25, confirmation_frames=3,
                 in_direction="top_to_bottom", edge_margin=45, missing_frames=8):
        # Keep legacy arguments accepted for notebook compatibility.
        if edge_margin < 1 or missing_frames < 1:
            raise ValueError("edge_margin and missing_frames must be positive")
        self.edge_margin = edge_margin
        self.missing_frames = missing_frames
        self.people = {}
        self.in_count = 0
        self.out_count = 0
        self.events = []
        self.frame_shape = None

    def _at_edge(self, x, y, width, height):
        m = self.edge_margin
        return x <= m or y <= m or x >= width - m or y >= height - m

    def update(self, track_id, center_y, frame_number=None, center_x=None, frame_shape=None):
        if center_x is None or frame_shape is None:
            # Legacy line-counter calls remain safe but don't produce edge events.
            return
        height, width = frame_shape[:2]
        x, y = center_x, center_y
        state = self.people.get(track_id)
        if state is None:
            entered_at_edge = self._at_edge(x, y, width, height)
            self.people[track_id] = {
                "last_x": x, "last_y": y, "last_seen": frame_number,
                "started_at_edge": entered_at_edge,
                "counted_in": entered_at_edge,
            }
            if entered_at_edge:
                self.in_count += 1
                self.events.append({"Track_ID": track_id, "Frame": frame_number, "Direction": "IN"})
            return
        state.update(last_x=x, last_y=y, last_seen=frame_number)

    def cleanup(self, active_track_ids, frame_number=None, frame_shape=None, max_missing_frames=None):
        """Count an OUT when a track disappears after reaching a frame edge."""
        active = set(active_track_ids)
        height, width = frame_shape[:2] if frame_shape is not None else (None, None)
        for track_id, state in list(self.people.items()):
            if track_id in active:
                continue
            last_seen = state["last_seen"]
            gap = frame_number - last_seen if frame_number is not None and last_seen is not None else 0
            if gap < self.missing_frames:
                continue
            if width is not None and self._at_edge(state["last_x"], state["last_y"], width, height):
                self.out_count += 1
                self.events.append({"Track_ID": track_id, "Frame": last_seen, "Direction": "OUT"})
            del self.people[track_id]
