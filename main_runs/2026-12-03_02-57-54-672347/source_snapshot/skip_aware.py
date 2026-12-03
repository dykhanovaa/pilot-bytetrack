"""ByteTrack-SkipAware v2. Explicit adaptation of ultralytics 8.3.0.

An unobserved frame is NOT an observed frame with zero detections.
Unobserved: advance original-frame clock and Kalman predictions, retain
confirmation state; output causal KF forecasts for confirmed tracked objects. Observed: delegate to upstream update,
including its treatment of a legitimately empty Boxes input.
No interpolation, no ReID, no learned motion model.
"""
from types import SimpleNamespace
import numpy as np
from ultralytics.engine.results import Boxes
from ultralytics.trackers.byte_tracker import BYTETracker, STrack
from ultralytics.trackers.basetrack import TrackState

PARAMS=dict(track_high_thresh=.5,track_low_thresh=.1,new_track_thresh=.6,
            track_buffer=30,match_thresh=.8,fuse_score=True)

def boxes(rows=(), shape=(540,960)):
    return Boxes(np.asarray(rows,dtype=np.float32).reshape(-1,6),orig_shape=shape)

def stock():
    return BYTETracker(SimpleNamespace(**PARAMS),frame_rate=25)

class SkipAware(BYTETracker):
    """SkipAware v2: expire BEFORE association on every original frame.

    age = next_original_frame - last_actual_observation.
    age <= 25 is eligible; age > 25 is removed before any association.
    This intentionally differs from upstream k=1 at overdue reactivation.
    """
    VERSION = 'ByteTrack-SkipAware-v2'

    def __init__(self):
        super().__init__(SimpleNamespace(**PARAMS),frame_rate=25)
        self.expiry_events = []

    def _expire_before_frame(self, frame):
        for attr in ('tracked_stracks','lost_stracks'):
            kept = []
            for track in getattr(self, attr):
                age = frame - track.end_frame
                if track.state == TrackState.Removed or age > self.max_time_lost:
                    if track.state != TrackState.Removed:
                        self.expiry_events.append(dict(frame=frame,id=int(track.track_id),
                            last_observed=int(track.end_frame),age=int(age)))
                    track.mark_removed()
                    if not any(t is track for t in self.removed_stracks):
                        self.removed_stracks.append(track)
                else:
                    kept.append(track)
            setattr(self,attr,kept)
        self.removed_stracks = self.removed_stracks[-999:]

    def step(self, detections=None, *, observed):
        if observed and detections is None:
            raise ValueError('Observed frame requires Boxes, possibly empty')
        if not observed and detections is not None:
            raise ValueError('Skipped frame has no detector result; use None')
        self._expire_before_frame(self.frame_id + 1)
        if observed:
            return super().update(detections)
        self.frame_id += 1
        pool = self.joint_stracks([t for t in self.tracked_stracks if t.is_activated],
                                 self.lost_stracks)
        self.multi_predict(pool)
        return np.asarray([t.result for t in self.tracked_stracks if t.is_activated],
                          dtype=np.float32).reshape(-1,8)

def state(tracker):
    rows=[]
    names={TrackState.New:'new',TrackState.Tracked:'tracked',
           TrackState.Lost:'lost',TrackState.Removed:'removed'}
    for collection in ('tracked_stracks','lost_stracks','removed_stracks'):
        for t in getattr(tracker,collection):
            rows.append(dict(id=int(t.track_id),state=names[t.state],
                confirmed=bool(t.is_activated),collection=collection,
                start=int(t.start_frame),last_observed=int(t.end_frame),
                xyxy=np.asarray(t.xyxy).round(3).tolist()))
    return rows
