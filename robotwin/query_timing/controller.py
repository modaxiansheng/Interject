"""Small policy-independent adapter for the two RoboTwin motion schedules."""
from dataclasses import dataclass
if __package__:
    from .query_schedule import decide
else:
    from query_schedule import decide

@dataclass(frozen=True)
class Event:
    step: int
    stall: bool
    query: bool
    retry: bool

class QueryController:
    """Use a fresh instance for each independent simulation.

    Call observe once per completed, nonterminal 50-step chunk while monitoring.
    Gripper toggles mean any change during that chunk. A retry sends the existing
    reset primitive to the robot. It does not restore the scene or restart time.
    """
    def __init__(self, schedule, limit):
        if schedule not in ('first','reserve') or limit < 400 or limit % 100:
            raise ValueError('expected first or reserve and a grid-aligned horizon of at least 400')
        self.schedule=schedule
        self.limit=limit
        self.queries=[]
        self.reset=0
        self.previous=0

    @property
    def monitoring(self):
        return not self.reset and len(self.queries)<3 and self.previous<self.limit-100

    def observe(self,step,left_cm,right_cm,grip_changed):
        if not self.monitoring:
            return None
        if step != self.previous+50:
            raise ValueError('supply each executed boundary, starting at step 50')
        self.previous=step
        if step<100:
            return None
        # Match the simulator feature construction. At a coincident grid point,
        # the event is labelled grid but a true stall still requests a reset.
        stalled=all(x is not None and round(float(x),2)<1.5 for x in (left_cm,right_cm)) and not grip_changed
        raw='grid' if step%100==0 else 'stall' if stalled else None
        query=decide(self.schedule,len(self.queries),step,stalled,self.limit,raw) is not None
        if query:self.queries.append(step)
        if query and stalled:self.reset=step
        return Event(step,stalled,query,query and stalled)
