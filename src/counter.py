
class PeopleCounter:

    def __init__(
        self,
        line_y,
        hysteresis=25,
        confirmation_frames=3,
        entry_direction="TOP_TO_BOTTOM"
    ):

        self.line_y = line_y
        self.hysteresis = hysteresis
        self.confirmation_frames = confirmation_frames
        self.entry_direction = entry_direction

        self.in_count = 0
        self.out_count = 0

        self.people = {}
        self.events = []

    def get_side(self, center_y):

        if center_y < self.line_y - self.hysteresis:
            return "TOP"

        elif center_y > self.line_y + self.hysteresis:
            return "BOTTOM"

        return None

    def update(self, track_id, center_y, frame_number):

        side = self.get_side(center_y)

        if side is None:
            return

        if track_id not in self.people:

            self.people[track_id] = {
                "stable_side": side,
                "candidate_side": None,
                "candidate_frames": 0
            }

            return

        person = self.people[track_id]

        if side == person["stable_side"]:

            person["candidate_side"] = None
            person["candidate_frames"] = 0

            return

        if side != person["candidate_side"]:

            person["candidate_side"] = side
            person["candidate_frames"] = 1

        else:

            person["candidate_frames"] += 1

        if person["candidate_frames"] >= self.confirmation_frames:

            previous_side = person["stable_side"]
            current_side = person["candidate_side"]

            if previous_side == "TOP" and current_side == "BOTTOM":

                direction = (
                    "IN"
                    if self.entry_direction == "TOP_TO_BOTTOM"
                    else "OUT"
                )

            else:

                direction = (
                    "OUT"
                    if self.entry_direction == "TOP_TO_BOTTOM"
                    else "IN"
                )

            if direction == "IN":
                self.in_count += 1
            else:
                self.out_count += 1

            self.events.append({
                "Track_ID": track_id,
                "Frame": frame_number,
                "Direction": direction
            })

            person["stable_side"] = current_side
            person["candidate_side"] = None
            person["candidate_frames"] = 0
