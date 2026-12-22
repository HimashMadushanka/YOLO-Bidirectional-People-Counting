class DoorZoneCounter:
    """Count completed directional crossings through one or more door zones."""

    def __init__(self, zones, confirmation_frames=3):
        if not zones:
            raise ValueError("Configure at least one door zone")
        self.zones = []
        for zone in zones:
            z = dict(zone)
            if not (z["x_min"] < z["x_max"] and z["y_min"] < z["y_max"]):
                raise ValueError("Door-zone bounds must have positive width and height")
            if z["axis"] not in {"vertical", "horizontal"}:
                raise ValueError("Door-zone axis must be vertical or horizontal")
            valid_sides = {"top", "bottom"} if z["axis"] == "vertical" else {"left", "right"}
            if z["interior_side"] not in valid_sides:
                raise ValueError("Interior side does not match the door-zone axis")
            self.zones.append(z)
        if confirmation_frames < 1:
            raise ValueError("confirmation_frames must be at least 1")
        self.confirmation_frames = confirmation_frames
        self.people = {}
        self.in_count = 0
        self.out_count = 0
        self.events = []

    def update(self, track_id, box, frame_number):
        x1, y1, x2, y2 = map(float, box)
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        per_track = self.people.setdefault(track_id, {})
        for index, zone in enumerate(self.zones):
            vertical = zone["axis"] == "vertical"
            if vertical and not zone["x_min"] <= cx <= zone["x_max"]:
                continue
            if not vertical and not zone["y_min"] <= cy <= zone["y_max"]:
                continue
            coordinate = cy if vertical else cx
            low = zone["y_min"] if vertical else zone["x_min"]
            high = zone["y_max"] if vertical else zone["x_max"]
            side = "low" if coordinate < low else "high" if coordinate > high else None
            if side is None:
                continue
            state = per_track.setdefault(index, {"stable": side, "candidate": None, "frames": 0, "status": "UNKNOWN"})
            if side == state["stable"]:
                state.update(candidate=None, frames=0)
                continue
            if side != state["candidate"]:
                state.update(candidate=side, frames=1)
            else:
                state["frames"] += 1
            if state["frames"] < self.confirmation_frames:
                continue
            interior_low = zone["interior_side"] in {"top", "left"}
            is_in = (side == "low") == interior_low
            direction = "IN" if is_in else "OUT"
            self.in_count += int(is_in)
            self.out_count += int(not is_in)
            self.events.append({"Track_ID": track_id, "Door": index + 1, "Frame": frame_number, "Direction": direction})
            state.update(stable=side, candidate=None, frames=0, status=direction)

    def status(self, track_id):
        states = self.people.get(track_id, {}).values()
        known = [state["status"] for state in states if state["status"] != "UNKNOWN"]
        return known[-1] if known else "UNKNOWN"
