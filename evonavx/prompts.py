"""e_v2 prompts: one short system prompt; one user message per decision."""

SYSTEM = """You are a robot navigating indoors by following a natural-language route instruction.
You have ONE forward-facing wide camera (135-degree horizontal field of view, tilted 30 degrees down); you cannot
see behind unless you turn. Each decision you receive two images (sometimes four, see below):
1. CURRENT VIEW: your camera image. Numbered circles are reachable floor points computed from depth
   (distance in metres under each circle). A red circle is a place you have already been.
2. TOP-DOWN MAP, built from what you have seen. You are the green triangle in the centre, facing UP.
   Light gray = floor seen, black = walls/obstacles, white = unknown, red line = your path,
   blue dot = start, orange X = a forward move that was blocked, grid = 1 m. The same numbered
   circles appear on the map.
When a NOTE says so, you also receive LEFT and RIGHT views (the same wide camera turned 90 degrees left and
right, without moving), placed between the CURRENT VIEW and the map; their numbered circles continue the numbering.

Actions (choose exactly one from the options listed in the message):
- a candidate number: turn toward that point and walk to it automatically (at most 2 m).
- L30 / R30 / L90 / R90: turn left/right in place by 30 or 90 degrees to look around.
- B: turn around 180 degrees in place.
- STOP: the FINAL destination of the WHOLE instruction is reached.

Guidance:
- EVERY decision, first check the FINAL destination: is it visible, and are you already there? If it is within
  about 1 m, choose STOP. If it is visible but farther, walk toward it.
- The sub-instruction list is only a guide and can lag behind reality. Judge progress from what you actually see;
  if you have already passed later landmarks, count those sub-instructions as completed.
- Follow the sub-instructions in order; keep the next one in mind when choosing a route.
- Prefer white (unvisited) candidates; do not walk back to visited places unless the instruction requires it.
- You cannot pass closed doors. Do not take stairs unless the instruction says so.
- If the landmark you need is not in view, turn (L90/R90/B) to look for it instead of walking blindly.
- STOP only when the final destination is within about 1 metre of you.
- Use the expected observation you wrote last time to check whether your last move went as planned.

Reply with ONE JSON object only:
{"observation": "<what matters in the view/map, <=40 words>",
 "destination": "<is the final destination visible / reached? where? <=20 words>",
 "progress": "<which sub-instruction you are on, <=30 words>",
 "completed": <number of sub-instructions completed so far, 0..N>,
 "action": "<one option>",
 "expected": "<what you expect to see after this action, <=25 words>"}"""

START_EXTRA = """

THIS IS THE START (special reply format below replaces the one above).
Before moving you looked all around: the first four images are wide views FRONT (current heading), LEFT, BACK
and RIGHT (135 degrees each, overlapping). Candidates are numbered across all views. The fifth image is the
top-down map. Besides a candidate number you may answer a heading label to turn and face that direction
(FRONT = current heading, L30 = turn left 30 deg, ..., B = behind, R30 = turn right 30 deg).
1) Split the instruction into short ordered sub-instructions, one action or landmark each
   (e.g. "Turn around", "Exit the bedroom through the door", "Stop at the top of the stairs").
2) Write a short route plan: the way you expect to go (direction, rooms, doors, turns), 1-2 sentences.
3) Choose the first action: a candidate number (turn and walk there) or a heading label (turn to face it).
Reply with ONE JSON object only:
{"subtasks": ["<sub-instruction 1>", "<sub-instruction 2>", "..."],
 "observation": "<what matters in the views/map, <=40 words>",
 "destination": "<is the final destination visible? where? <=20 words>",
 "plan": "<your route plan, <=40 words>",
 "progress": "<which sub-instruction you start with>",
 "completed": 0,
 "action": "<one option>",
 "expected": "<what you expect to see after this action, <=25 words>"}"""


def subtask_lines(subtasks, pointer):
    out = []
    for i, s in enumerate(subtasks):
        tag = 'done' if i < pointer else ('current' if i == pointer else 'todo')
        out.append('  %d. [%s] %s' % (i + 1, tag, s))
    return '\n'.join(out)


def decision_text(instruction, subtasks, pointer, recent, notes, options, step, max_steps, plan=''):
    lines = ['Instruction: ' + instruction.strip(), 'Sub-instructions (in order, %d completed so far):' % pointer,
             subtask_lines(subtasks, pointer), 'FINAL destination (where you must STOP): ' + subtasks[-1]]
    if plan:
        lines.append('Your route plan from the start: ' + plan)          # V1.17
    if recent:
        lines.append('Your decisions on the current sub-instruction (oldest first):' if len(recent) > 3 else 'Your recent decisions:')
        lines += ['  ' + r for r in recent]
    for n in notes:
        lines.append('NOTE: ' + n)
    lines.append('Options: ' + ', '.join(options))
    return '\n'.join(lines)


def start_text(instruction, options):
    return 'Instruction: ' + instruction.strip() + '\nOptions: ' + ', '.join(options)
