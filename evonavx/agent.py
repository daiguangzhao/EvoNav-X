"""e_v2 episode loop: ONE model call per decision, grounded candidates executed by a
deterministic controller, self-built top-down map, HSGM-style two-stage stop.

Per decision: current view with numbered depth candidates + egocentric map -> model picks a
candidate / turn / STOP and says whether the current sub-instruction is done. The controller
turns toward the candidate and walks up to 3 m (depth safety checked before every forward).
The first STOP never ends the episode: the next decision re-asks with a 1 m ring on the map;
a second consecutive STOP ends it. Step cap 100 primitives (STOP at step 99 as in e_v1).
V1.4w (= V1.4 with a wide camera for the model): CURRENT VIEW is the rgb_wide sensor (960x540, HFOV 135, 30 deg down).
V1.13 (route B = V1.4w + LEFT/RIGHT wide views only when needed + verify-before-stop): two more wide sensors at +-90 deg
yaw (rgb_wide_left/right) are shown, together with candidates from the existing +-90 deg standard depth sensors, only
(a) on the re-check after a first STOP, (b) right after a sub-instruction is completed, (c) right after a blocked move.
They are read from extra sensors (no turning, no primitive steps).
V1.16 (= V1.13 + high-resolution wide start look-around): the one-time start decision sees FRONT/LEFT/BACK/RIGHT wide
views (rgb_wide, rgb_wide_left, rgb_wide_back, rgb_wide_right; driver run_one_wide4.py) instead of the 12-tile 224 px
mosaic; start candidates are unchanged (12-view standard depth panorama), each drawn in the nearest wide view.
V1.17 (= V1.16 + route memory): the start reply also gives a short route plan that is repeated in every decision, and
every decision lists all decisions taken on the current sub-instruction (up to 8, each with what was expected) instead
of only the last three (the last three are still used right after a sub-instruction changes).
"""
import json
import math
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from . import geometry as G
from .llm import parse_json
from .prompts import SYSTEM, START_EXTRA, decision_text, start_text

TURNS = {'L30': 2, 'R30': -2, 'L90': 6, 'R90': -6, 'B': 12}
VIEW_LABELS = ['FRONT', 'L30', 'L60', 'L90', 'L120', 'L150', 'B', 'R150', 'R120', 'R90', 'R60', 'R30']
MAX_FORMAT_ATTEMPTS = 3
SIDE = ((90, 'rgb_wide_left', 'depth_90.0', 'LEFT VIEW'), (270, 'rgb_wide_right', 'depth_270.0', 'RIGHT VIEW'))   # V1.13
START_WIDE = ((0, 'rgb_wide', 'FRONT (current heading)'), (90, 'rgb_wide_left', 'LEFT'), (180, 'rgb_wide_back', 'BACK'),
              (-90, 'rgb_wide_right', 'RIGHT'))   # V1.16: start look-around views (yaw, sensor, label)
VERIFY_NOTE = ('You chose STOP last time. Before finishing, also check the LEFT and RIGHT views (images 2 and 3) together with '
               'the CURRENT VIEW; the blue ring on the map is 1 m around you. Check the WHOLE instruction: is its FINAL '
               'destination within about 1 m, and do its details hold here (the room you should be in, objects that should be '
               'on your left, right or in front)? If yes, reply STOP again to finish. If the true destination is visible in '
               'another view, go to the numbered point nearest to it. If it is not here, choose another action to keep searching.')
SIDE_REASON = {'subtask': 'you just completed a sub-instruction', 'blocked': 'your last move was blocked'}


def norm180(a):
    return (a + 180.0) % 360.0 - 180.0


class Episode:
    def __init__(self, env, model, out_dir, safety, max_steps=100, proposal_cls=None):
        self.env, self.model, self.safety = env, model, safety
        self.out = Path(out_dir); (self.out / 'frames').mkdir(parents=True); (self.out / 'calls').mkdir()
        self.trace = (self.out / 'trace.jsonl').open('x')
        self.max_steps, self.Proposal = max_steps, proposal_cls
        self.pose, self.map = G.Pose(), G.TopDownMap()
        self.receipts, self.calls, self.decisions = [], [], []
        self.subtasks, self.pointer = [], 0
        self.stop_pending, self.notes_next = False, []
        self.format_failures = 0
        self.side_reason = None    # V1.13: why the next decision gets LEFT/RIGHT views
        self.plan = ''             # V1.17: route plan written at the start

    # ---------- bookkeeping ----------
    def write(self, event, **payload):
        self.trace.write(json.dumps(dict(event=event, **payload), ensure_ascii=False) + '\n'); self.trace.flush()

    def save_frame(self, frame):
        Image.fromarray(np.asarray(frame.rgb, dtype=np.uint8)).save(self.out / 'frames' / ('step%d_rgb.png' % frame.step_id))
        z = np.asarray(frame.depth_m, dtype=np.float32)
        z = z[..., 0] if z.ndim == 3 else z
        Image.fromarray(np.rint(np.clip(np.where(np.isfinite(z), z, 0), 0, 10) * 25.5).astype(np.uint8)).save(
            self.out / 'frames' / ('step%d_depth.png' % frame.step_id))

    @property
    def step(self):
        return len(self.receipts)

    def primitive(self, action, reason):
        """Execute one native action; returns the receipt."""
        frame = self.frame
        p = self.Proposal(frame.episode_id, frame.step_id, 0, 'S%d' % (self.pointer + 1), action, 'e_v2', reason)
        receipt = self.env.step(p)
        self.receipts.append(receipt)
        self.pose.update(receipt.translation_m, receipt.yaw_deg)
        self.frame = receipt.after
        self.save_frame(self.frame)
        if not receipt.done:
            self.map.integrate(self.frame.depth_m, self.pose.x, self.pose.z, self.pose.yaw)
        self.write('receipt', step=receipt.step_id, action=action, translation_m=receipt.translation_m,
                   yaw_deg=receipt.yaw_deg, collided=receipt.collided, done=receipt.done, reason=reason)
        return receipt

    def budget_left(self):
        return self.step < self.max_steps - 1

    def turn(self, n, reason):
        for _ in range(abs(n)):
            if not self.budget_left():
                return
            self.primitive('TURN_LEFT' if n > 0 else 'TURN_RIGHT', reason)

    def walk(self, dist, reason):
        """Forward up to dist metres; stop on depth refusal, collision or no motion."""
        moved, k = 0.0, max(1, int(round(dist / 0.25)))
        for _ in range(k):
            if not self.budget_left():
                return moved, 'budget'
            if not self.safety.summarize(self.frame.depth_m)['forward_allowed']:
                self.map.blocked.append((self.pose.x, self.pose.z, self.pose.yaw))
                return moved, 'depth_refused'
            r = self.primitive('MOVE_FORWARD', reason)
            moved += r.translation_m
            if r.collided:
                self.map.blocked.append((self.pose.x, self.pose.z, self.pose.yaw))
                return moved, 'collision'
            if r.translation_m < 0.05:
                return moved, 'no_motion'
        return moved, 'completed'

    # ---------- model ----------
    def ask(self, stage, system, text, images, valid, tag):
        feedback, result = '', None
        for attempt in range(1, MAX_FORMAT_ATTEMPTS + 1):
            reply = self.model.call(system, text + feedback, images)
            rec = dict(stage=stage, step=self.step, attempt=attempt, text=text + feedback,
                       prompt_tokens=reply['prompt_tokens'], completion_tokens=reply['completion_tokens'],
                       reasoning_tokens=reply['reasoning_tokens'], reasoning_chars=reply['reasoning_chars'],
                       latency_s=reply['latency_s'], finish_reason=reply['finish_reason'], model=reply['model'],
                       transport=reply['transport'], content=reply['content'], images=tag)
            self.calls.append(rec)
            try:
                value = parse_json(reply['content'])
                action = str(value.get('action', '')).strip().upper().replace(' ', '')
                if action not in valid:
                    raise ValueError('illegal action %r' % value.get('action'))
                value['action'] = action
                rec['status'] = 'accepted'
                self.write('call', **rec)
                return value
            except ValueError as error:
                rec['status'] = 'rejected:%s' % error
                self.write('call', **rec)
                feedback = ('\n\nYour previous reply was invalid (%s). Reply with ONE JSON object whose "action" is '
                            'exactly one of: %s.' % (error, ', '.join(valid)))
        self.format_failures += 1
        return None

    # ---------- start ----------
    def start(self, instruction):
        self.instruction = instruction
        self.frame, panorama = self.env.start()
        self.save_frame(self.frame)
        tiles, gcands, gworld = [], [], []
        for k, yaw in enumerate(sorted(panorama)):
            self.map.integrate(panorama[yaw][1], 0.0, 0.0, math.radians(yaw))
        pc = G.panorama_candidates({yaw: panorama[yaw][1] for yaw in panorama})
        assigned = {c: [] for c, _, _ in START_WIDE}   # V1.16: each candidate drawn in the nearest wide view
        for y, b, g, d in pc:
            c = min((c for c, _, _ in START_WIDE), key=lambda c: abs(norm180(g - c)))
            assigned[c].append((norm180(g - c), d, g))
        n = 1
        for c, key, label in START_WIDE:
            mine = sorted(assigned[c], key=lambda t: -t[0])          # left to right within the view
            tiles.append(G.wide_overlay(self.env.raw[key], [(bw, d) for bw, d, g in mine], [False] * len(mine), first=n, label=label))
            n += len(mine)
            for bw, d, g in mine:
                a = math.radians(g)
                gcands.append((g, d)); gworld.append((-d * math.sin(a), -d * math.cos(a)))
        mapimg = self.map.render(self.pose, cand_world=gworld, visited=[False] * len(gworld))
        names = ['start_%s.jpg' % label.split()[0].lower() for _, _, label in START_WIDE] + ['start_map.jpg']
        for im, nm in zip(tiles + [mapimg], names):
            im.save(self.out / 'calls' / nm)
        options = [str(i) for i in range(1, len(gcands) + 1)] + VIEW_LABELS
        value = self.ask('start', SYSTEM + START_EXTRA, start_text(instruction, options), tiles + [mapimg],
                         set(options), names)
        if value is None:
            self.subtasks = [instruction.strip()]
            self.write('start', subtasks=self.subtasks, action=None, fallback=True)
            return
        st = value.get('subtasks')
        self.subtasks = [str(s).strip() for s in st if str(s).strip()] if isinstance(st, list) and st else [instruction.strip()]
        act = value['action']
        self.plan = ' '.join(str(value.get('plan', '')).split())[:300]   # V1.17
        self.write('start', subtasks=self.subtasks, response=value, n_candidates=len(gcands))
        if act.isdigit():
            b, d = gcands[int(act) - 1]
            self.turn(int(round(b / 15.0)), 'start candidate %s' % act)
            moved, why = self.walk(d, 'start candidate %s' % act)
            summary = 'start: chose candidate %s -> walked %.2f m (%s)' % (act, moved, why)
        else:
            yaw = 30 * VIEW_LABELS.index(act)
            self.turn(int(round(norm180(yaw) / 15.0)), 'start face %s' % act)
            summary = 'start: turned to face view %s' % act
        self.decisions.append(dict(step=0, action=act, summary=summary, expected=str(value.get('expected', ''))[:200], ptr=0,
                                   pose=(self.pose.x, self.pose.z)))

    def side_depth(self, key):
        """V1.13: metric depth of an extra (side) depth sensor, same calibration as the frontal frame."""
        normalized, lo, hi = self.env.depth_config
        z = np.asarray(self.env.raw[key], dtype=np.float32).copy()
        return lo + z * (hi - lo) if normalized else z

    # ---------- main loop ----------
    def decide(self):
        reason = 'verify' if self.stop_pending else self.side_reason   # V1.13: LEFT/RIGHT views only when needed
        self.side_reason = None
        cands, prof = G.candidates(self.frame.depth_m)
        n_front, side = len(cands), []
        if reason:
            for yaw, rgb_key, depth_key, label in SIDE:
                sc, _ = G.candidates(self.side_depth(depth_key))
                side.append((rgb_key, label, sc, len(cands)))
                cands = cands + [(norm180(yaw + b), d) for b, d in sc]
        world = [self.pose.ahead(b, d) for b, d in cands]
        visited = [self.pose.visited(wx, wz) for wx, wz in world]
        notes = list(self.notes_next); self.notes_next = []
        if len(self.decisions) >= 3:
            px, pz = self.decisions[-3]['pose']
            if math.hypot(self.pose.x - px, self.pose.z - pz) < 0.5:
                notes.append('You moved less than 0.5 m over your last 3 decisions. If you are stuck or looping, '
                             'choose a different, unvisited direction (or turn to look elsewhere).')
        if reason == 'verify':
            notes.append(VERIFY_NOTE)
        elif reason:
            notes.append('This time you also see LEFT and RIGHT views (images 2 and 3) because %s; numbered points in them are '
                         'reachable floor points to your left and right (the same numbers are on the map).' % SIDE_REASON[reason])
        if self.stop_pending and not reason:
            ahead = G.ahead_clearance(self.frame.depth_m)
            notes.append('You chose STOP last time. Check again carefully: the blue ring on the map is 1 m around you. '
                         'Is the FINAL destination of the instruction within about 1 m? Nearest obstacle straight ahead: %s. '
                         'Reply STOP again to finish, or choose another action to get closer.'
                         % ('%.1f m' % ahead if ahead is not None else 'none within 10 m'))
        cur = [d for d in self.decisions if d.get('ptr') == self.pointer]          # V1.17: whole current sub-instruction
        hist = cur[-8:] if len(cur) > 3 else self.decisions[-3:]
        recent = ['%s (you expected: %s)' % (d['summary'], d['expected']) for d in hist]
        options = [str(i) for i in range(1, len(cands) + 1)] + list(TURNS) + ['STOP']
        view = G.wide_overlay(self.env.raw['rgb_wide'], cands[:n_front], visited[:n_front],
                              label='CURRENT VIEW (front)' if side else None)   # V1.4w: the model sees the wide camera
        side_imgs = [G.wide_overlay(self.env.raw[k], sc, visited[i0:i0 + len(sc)], first=i0 + 1, label=lab)
                     for k, lab, sc, i0 in side]
        mapimg = self.map.render(self.pose, cand_world=world, visited=visited, stop_ring=self.stop_pending)
        tag = ['step%d_view.jpg' % self.step] + ['step%d_%s.jpg' % (self.step, lab.split()[0].lower()) for _, lab, _, _ in side] + ['step%d_map.jpg' % self.step]
        for im, t in zip([view] + side_imgs + [mapimg], tag):
            im.save(self.out / 'calls' / t)
        text = decision_text(self.instruction, self.subtasks, self.pointer, recent, notes, options, self.step, self.max_steps,
                             plan=self.plan)
        value = self.ask('decide', SYSTEM, text, [view] + side_imgs + [mapimg], set(options), tag)
        step0 = self.step
        if value is None:                         # format failure after retries: safe look-around
            self.turn(TURNS['L90'], 'format_fallback')
            self.decisions.append(dict(step=step0, action='L90', summary='step %d: (invalid reply) turned left 90' % step0, ptr=self.pointer,
                                       expected='', pose=(self.pose.x, self.pose.z)))
            return False
        act = value['action']
        try:                                      # V1.1: model reports how many sub-instructions are done (may jump ahead)
            done = int(float(value.get('completed', self.pointer)))
        except (TypeError, ValueError):
            done = self.pointer
        before = self.pointer
        self.pointer = max(self.pointer, min(done, len(self.subtasks) - 1))
        if self.pointer > before:
            self.side_reason = 'subtask'          # V1.13: look left/right right after completing a sub-instruction
        if act == 'STOP':
            if self.stop_pending:
                self.write('decision', step=step0, action=act, response=value, n_candidates=len(cands), terminal=True, side=reason)
                return True
            self.stop_pending = True
            summary = 'step %d: proposed STOP (not yet final; re-check requested)' % step0
        else:
            self.stop_pending = False
            if act in TURNS:
                self.turn(TURNS[act], 'turn %s' % act)
                summary = 'step %d: turned %s' % (step0, act)
            else:
                b, d = cands[int(act) - 1]
                self.turn(int(round(b / 15.0)), 'candidate %s' % act)
                moved, why = self.walk(d, 'candidate %s' % act)
                summary = 'step %d: walked to candidate %s, moved %.2f m%s' % (
                    step0, act, moved, '' if why == 'completed' else ' (stopped early: %s)' % why.replace('_', ' '))
                if why in ('collision', 'depth_refused'):
                    self.notes_next.append('Your last move was blocked after %.2f m (orange X on the map).' % moved)
                    self.side_reason = 'blocked'          # V1.13
        self.decisions.append(dict(step=step0, action=act, summary=summary, expected=str(value.get('expected', ''))[:200], ptr=self.pointer,
                                   pose=(self.pose.x, self.pose.z)))
        self.write('decision', step=step0, action=act, response=value, n_candidates=len(cands),
                   candidates=cands, visited=visited, pointer=self.pointer, summary=summary, side=reason)
        return False

    def run(self, instruction):
        began = time.monotonic()
        self.start(instruction)
        cause = None
        while True:
            if not self.budget_left():
                cause = 'primitive_budget'; break
            if self.decide():
                cause = 'model_stop'; break
        receipt = self.primitive('STOP', cause)
        metrics = self.env.final_metrics()
        result = dict(termination_cause=cause, executed_steps=self.step, metrics=metrics,
                      model_calls=len(self.calls), decisions=len(self.decisions),
                      prompt_tokens=sum(c['prompt_tokens'] or 0 for c in self.calls),
                      completion_tokens=sum(c['completion_tokens'] or 0 for c in self.calls),
                      format_rejections=sum(c['status'] != 'accepted' for c in self.calls),
                      format_failures=self.format_failures, subtasks=self.subtasks, final_pointer=self.pointer,
                      elapsed_s=time.monotonic() - began, done=receipt.done)
        self.write('end', **result)
        self.trace.close()
        return result
