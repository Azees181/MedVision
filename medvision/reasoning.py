"""Knowledge-based, goal-based workflow agent: propositional rules, forward chaining.

Scores are operating-point-normalized outputs, not confidence or probabilities.
The 0.60 band and count of 3 are experimental workflow policies, not clinical rules.
"""
from dataclasses import dataclass, field
from math import isfinite
from typing import Callable

OPERATING_POINT = 0.50
STRONG_BAND = 0.60
BORDERLINE_COUNT = 3
MAX_GRADCAM = 3
BAND_NOTE = ('0.50 is the checkpoint operating point. The 0.60 display band and '
             'three-borderline review rule are experimental, not validated.')


@dataclass(frozen=True, order=True)
class Fact:
    name: str
    subject: str = ''

    def __str__(self):
        return f'{self.name}({self.subject})' if self.subject else self.name


@dataclass(frozen=True, order=True)
class Action:
    name: str
    subject: str = ''

    def __str__(self):
        return f'{self.name}({self.subject})' if self.subject else self.name


@dataclass
class ReasoningTrace:
    events: list[str] = field(default_factory=list)

    def add(self, message):
        self.events.append(message)


@dataclass
class WorkingMemory:
    scores: dict[str, float]
    facts: set[Fact] = field(default_factory=set)
    proposed: set[Action] = field(default_factory=set)
    completed: set[Action] = field(default_factory=set)
    trace: ReasoningTrace = field(default_factory=ReasoningTrace)

    def has(self, name, subject=''):
        return Fact(name, subject) in self.facts

    def subjects(self, name):
        return sorted(f.subject for f in self.facts if f.name == name)


@dataclass(frozen=True)
class Rule:
    name: str
    # Each condition returns (grounded subject, supporting evidence) matches.
    condition: Callable[[WorkingMemory], list[tuple[str, str]]]
    conclusion: str = ''
    action: str = ''


def score_matches(memory, low, high):
    if not memory.has('scores_ready'):
        return []
    return [(n, f'score({n})={s:.4f}') for n, s in memory.scores.items()
            if low <= s < high]


def borderline_matches(memory):
    count = len(memory.subjects('borderline_finding'))
    return [('', f'{count} borderline findings (experimental count rule)')] if count >= BORDERLINE_COUNT else []


def cam_matches(memory):
    return [(n, f'higher_score_finding({n}) and no Grad-CAM')
            for n in memory.subjects('higher_score_finding')
            if not memory.has('gradcam_available', n)]


def review_matches(memory):
    return [('', 'many_near_threshold (workflow heuristic)')] if memory.has('many_near_threshold') else []


def no_higher_score_matches(memory):
    # Closed-world test over the complete set of scores, not unknown facts.
    # R1 has already run before R6; also check the observed scores explicitly.
    if (memory.has('scores_ready') and not memory.subjects('higher_score_finding')
            and all(s < STRONG_BAND for s in memory.scores.values())):
        return [('', 'complete scores; no higher_score_finding')]
    return []


RULES = (
    Rule('R1', lambda m: score_matches(m, STRONG_BAND, float('inf')), 'higher_score_finding'),
    Rule('R2', lambda m: score_matches(m, OPERATING_POINT, STRONG_BAND), 'borderline_finding'),
    Rule('R3', borderline_matches, 'many_near_threshold'),
    Rule('R4', cam_matches, action='generate_gradcam'),
    Rule('R5', review_matches, 'softened_wording', 'mark_for_review'),
    Rule('R6', no_higher_score_matches, action='withhold_final_assessment'),
    Rule('R7', lambda m: [('', 'image_invalid')] if m.has('image_invalid') else [],
         action='request_new_image'),
)


def forward_chain(memory, rules=RULES, max_iterations=20):
    """Monotonic inference: add new grounded facts/actions until a fixpoint."""
    for _ in range(max_iterations):
        changed = False
        for rule in rules:
            for subject, evidence in rule.condition(memory):
                effects = []
                if rule.conclusion:
                    fact = Fact(rule.conclusion, subject)
                    if fact not in memory.facts:
                        memory.facts.add(fact)
                        effects.append(f'concluded {fact}')
                if rule.action:
                    action = Action(rule.action, subject)
                    if action not in memory.proposed:
                        memory.proposed.add(action)
                        effects.append(f'action {action}')
                if effects:
                    changed = True
                    memory.trace.add(f'Rule {rule.name} fired because {evidence} -> ' + '; '.join(effects))
        if not changed:
            return
    raise RuntimeError('Forward-chaining iteration limit reached.')


def choose_action(memory):
    """Goal-based priority policy; no search/planning algorithm is claimed."""
    priorities = {'request_new_image': 0, 'withhold_final_assessment': 1,
                  'mark_for_review': 2, 'generate_gradcam': 3}
    pending = memory.proposed - memory.completed
    if not pending:
        return None
    return min(pending, key=lambda a: (priorities[a.name],
                                       -memory.scores.get(a.subject, 0), a.subject))


def tier_for_score(score):
    if score >= STRONG_BAND:
        return 'AI-flagged'
    if score >= OPERATING_POINT:
        return 'Requires review'
    return 'Not flagged'


def run_reasoning(scores=(), *, image_invalid=False, invalid_reason='',
                  generate_gradcam=None, max_steps=32):
    """Perceive -> infer -> select -> execute -> observe -> infer -> stop.

    generate_gradcam(label) returns a heatmap or None. Actual image processing
    remains in pipeline.py; the reasoning engine is standard-library only.
    """
    observed = {} if image_invalid else dict(scores)
    if not image_invalid and (not observed or any(not isfinite(s) or not 0 <= s <= 1
                                                   for s in observed.values())):
        raise ValueError('Expected finite scores in [0, 1].')
    memory = WorkingMemory(dict(sorted(observed.items(), key=lambda item: (-item[1], item[0]))))
    heatmaps = {}
    warnings = []
    attempts = 0
    if image_invalid:
        memory.facts.add(Fact('image_invalid'))
        memory.trace.add('Perception: image_invalid; inference not run.')
    else:
        memory.facts.update({Fact('image_valid'), Fact('scores_ready')})
        memory.trace.add(f'Perception: {len(observed)} model scores received.')

    for _ in range(max_steps):
        forward_chain(memory)
        action = choose_action(memory)
        if action is None:
            memory.trace.add('Stop: fixpoint reached; no pending actions.')
            break
        memory.completed.add(action)
        label = action.subject
        if action.name == 'request_new_image':
            memory.facts.add(Fact('new_image_requested'))
            memory.trace.add('Executed request_new_image -> new_image_requested.')
        elif action.name == 'withhold_final_assessment':
            memory.facts.add(Fact('assessment_withheld'))
            memory.trace.add('Executed withhold_final_assessment -> assessment_withheld.')
        elif action.name == 'mark_for_review':
            memory.facts.add(Fact('review_marked'))
            memory.trace.add('Executed mark_for_review -> review_marked.')
        elif action.name == 'generate_gradcam':
            if attempts >= MAX_GRADCAM:
                # Consume all remaining Grad-CAM requests, keeping the audit trail.
                skipped = [action] + sorted(a for a in memory.proposed - memory.completed
                                            if a.name == 'generate_gradcam')
                for item in skipped:
                    memory.completed.add(item)
                    memory.facts.add(Fact('gradcam_skipped', item.subject))
                memory.trace.add('Grad-CAM cap (3) -> skipped ' + ', '.join(a.subject for a in skipped))
                continue
            attempts += 1
            try:
                heatmap = generate_gradcam(label) if generate_gradcam else None
                if heatmap is None:
                    raise ValueError('No informative attribution returned.')
                heatmaps[label] = heatmap
                memory.facts.add(Fact('gradcam_available', label))
                memory.trace.add(f'Executed {action} -> gradcam_available({label}).')
            except Exception as error:
                memory.facts.add(Fact('gradcam_failed', label))
                warnings.append(f'Grad-CAM unavailable for {label}: {type(error).__name__}.')
                memory.trace.add(f'Executed {action} -> gradcam_failed({label}).')
    else:
        raise RuntimeError('Agent action limit reached.')

    tiers = [(n, s, tier_for_score(s)) for n, s in memory.scores.items()]
    strong = [n for n, _, t in tiers if t == 'AI-flagged']
    border = [n for n, _, t in tiers if t == 'Requires review']
    below = [n for n, _, t in tiers if t == 'Not flagged']
    request = memory.has('new_image_requested')
    withheld = memory.has('assessment_withheld')
    review = memory.has('review_marked')
    if request:
        conclusion = 'Analysis withheld. Provide a valid, confirmed frontal chest X-ray. ' + invalid_reason
    else:
        conclusion = (f'{len(strong)+len(border)} finding(s) reached the 0.50 operating point: '
                      f'{len(strong)} in the experimental higher-score band and {len(border)} '
                      f'in the review band. {len(below)} below the operating point.')
        if strong:
            conclusion += ' Higher-band outputs: ' + ', '.join(n.replace('_', ' ') for n in strong) + '.'
        if review:
            conclusion += ' Review requested by the experimental count rule; this is not a validated uncertainty estimate.'
        if withheld:
            conclusion += ' Final assessment withheld: no finding reached the higher-score band; this is NOT a normal result.'
        conclusion += ' These outputs do not establish or exclude disease. Clinical interpretation requires a qualified radiologist.'
    return {'tiers': tiers, 'strong': strong, 'borderline': border, 'below': below,
            'heatmaps': heatmaps, 'trace': memory.trace.events, 'facts': sorted(map(str, memory.facts)),
            'warnings': warnings, 'request_new_image': request, 'withheld': withheld,
            'mark_for_review': review, 'abstained': request or withheld,
            'conclusion': conclusion, 'invalid_reason': invalid_reason,
            'attempts': attempts, 'skipped': memory.subjects('gradcam_skipped'),
            'failed': memory.subjects('gradcam_failed')}
