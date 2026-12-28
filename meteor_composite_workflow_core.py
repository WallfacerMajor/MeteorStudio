"""Pure logical counts and export readiness shared by desktop and CLI."""


def usable_mark(stroke):
    return not stroke.erase and stroke.opacity > 0 and bool(stroke.points)


def meteor_object_count(strokes, active_keys):
    """Count visible logical meteors, not brush paths inside a group."""
    seen = set()
    for key, marks in strokes.items():
        if key not in active_keys:
            continue
        for index, mark in enumerate(marks):
            if usable_mark(mark):
                identity = (key, 'group', mark.group_id) if mark.group_id else (key, 'stroke', index)
                seen.add(identity)
    return len(seen)
