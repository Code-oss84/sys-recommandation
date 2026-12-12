from collections import defaultdict

from sqlalchemy import select

from ..analytics_metrics import played_intervals
from ..db import Event, Feedback, LearningSession
from ..metrics import coverage

MAX_EVENTS = 100000


def rating_matrix(db, resources):
    ids = [r.id for r in resources]
    if not ids:
        return {}
    by_id = {r.id: r for r in resources}
    values = defaultdict(dict)
    for session in db.scalars(select(LearningSession).where(LearningSession.resource_id.in_(ids))):
        values[session.user_id].setdefault(session.resource_id, 3.0)
    events = list(db.scalars(select(Event).where(Event.resource_id.in_(ids)).order_by(Event.received_at, Event.event_id).limit(MAX_EVENTS)))
    grouped = defaultdict(list)
    for event in events:
        grouped[(event.user_id, event.resource_id)].append(event)
    for (user_id, resource_id), rows in grouped.items():
        resource = by_id[resource_id]
        if resource.kind == 'video':
            intervals = played_intervals(rows)
            if intervals:
                values[user_id][resource_id] = 1 + 4 * coverage(intervals, resource.duration)['coverage']
        elif any(event.event_type == 'resource_download' for event in rows):
            values[user_id][resource_id] = 3.0
    for feedback in db.scalars(select(Feedback).where(Feedback.resource_id.in_(ids))):
        row = values[feedback.user_id]
        if feedback.useful is not None:
            row[feedback.resource_id] = 5.0 if feedback.useful else 1.0
        elif feedback.favorite:
            row[feedback.resource_id] = max(row.get(feedback.resource_id, 0.0), 4.0)
    return {user_id: dict(ratings) for user_id, ratings in values.items()}
