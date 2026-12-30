"""Two camera questions, each in its own forward pass. No motion-flag text in the prompts."""
def prompts(instr):
 task='Robot task: '+instr+'. The images show the same instant, left, right and wrist views. '
 return [
  task+'Look between the fingers, using the wrist camera to distinguish a held object from the background. Is the gripper holding or pushing an object that helps accomplish this goal? A means yes. B means no or unclear. Answer A or B only.',
  task+'Look at the two gripper fingertips in the wrist view. Is the gripper empty, off target or caught on the wrong object? A means yes. B means no or unclear. Respond with just one letter A or B.']
def decisions(closed,cm,phase,a,b):
 # All decision functions are fixed before validation labels from the model are collected.
 eligible=bool(closed and phase<2/3)
 free=(a=='B' and b=='A')
 return dict(all=True,closed=closed,early_closed=eligible,empty=free,protect=(a=='B'),
             endorsed=eligible and a=='B',jam=eligible and b=='A',consensus=eligible and free,
             conflict=eligible and (free or cm>=4.5 and a=='B'),mechanical=eligible and cm>=4.5)

def deploy(closed,width,step,cap,a=None,b=None):
    conflict=bool(closed and 3*step<2*cap and width>=0.045)
    return conflict or (a=='B' and b=='A')
