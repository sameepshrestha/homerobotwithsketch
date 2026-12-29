import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field


OLLAMA_URL = os.environ.get('OLLAMA_HOST_URL', 'http://127.0.0.1:11434')
MODEL = os.environ.get('CS685_LLM_MODEL', 'qwen3.5:9b')
KEEP_ALIVE = '30m'
FIRST_TIMEOUT = 90.0
WARM_TIMEOUT = 20.0
PRONOUNS = {'it', 'them', 'they', 'both', 'this', 'that', 'these', 'those', 'one', 'each', 'all', 'everything'}
STOP = {'the', 'a', 'an', 'of', 'my', 'your', 'our'}

_warm = False


class Invalid(Exception):
    pass


ITEM_ALIASES = {
    'water_bottle': ['water bottle', 'bottle', 'water'],
    'milk_carton': ['milk carton', 'milk', 'carton'],
    'jam_jar': ['jam jar', 'jar', 'jam', 'jelly jar', 'jelly'],
}

FURNITURE_ALIASES = {
    'nightstand': ['bedside table', 'night stand', 'nightstand', 'bedside'],
    'coffee_table': ['coffee table'],
    'counter': ['kitchen counter', 'counter', 'countertop'],
    'drawer': ['drawer', 'kitchen drawer'],
    'cabinet': ['cabinet', 'cupboard'],
    'dining_table': ['dining table'],
    'table': ['table'],
    'bed': ['bed'],
    'sofa': ['sofa', 'couch'],
    'bookshelf': ['bookshelf', 'shelf', 'bookcase'],
    'sink': ['sink', 'kitchen sink', 'basin'],
    'fridge': ['fridge', 'refrigerator'],
}

ROOMS = {
    'kitchen': ['kitchen'],
    'living_room': ['living room', 'lounge'],
    'bedroom': ['bedroom'],
    'hallway': ['hallway', 'hall'],
}

GENERIC = {'table': ['coffee_table', 'nightstand', 'dining_table', 'table']}


@dataclass
class Question:
    text: str
    options: list = field(default_factory=list)


def _find_alias(text, aliases):
    best = None
    for name, words in aliases.items():
        for w in words:
            if re.search(r'\b%s\b' % re.escape(w), text) and (best is None or len(w) > len(best[1])):
                best = (name, w)
    return best


def _place_hints(kb):
    hints = {}
    groups = {}
    for f in kb.furniture.values():
        groups.setdefault((f.type, f.room), []).append(f)
    for fs in groups.values():
        hs = sorted({round(f.top_height, 2) for f in fs})
        if len(hs) < 2:
            continue
        for f in fs:
            h = round(f.top_height, 2)
            if h == hs[-1]:
                hints[f.id] = 'top'
            elif h == hs[0]:
                hints[f.id] = 'bottom'
    return hints


def vocabulary(kb):
    hints = _place_hints(kb)
    lines = ['ITEMS (movable):']
    for it in kb.items.values():
        words = list(ITEM_ALIASES.get(it.type, [it.type.replace('_', ' ')]))
        where = ' %s %s' % tuple(it.relation) if it.relation and it.relation[0] in ('on', 'in') else ''
        lines.append('- %s: %s (called %s)%s' % (
            it.id, it.type.replace('_', ' '), ', '.join('"%s"' % w for w in words), where))
    lines.append('PLACES (furniture; cannot be moved):')
    for f in kb.furniture.values():
        words = list(FURNITURE_ALIASES.get(f.type, [f.type.replace('_', ' ')]))
        for g, ts in GENERIC.items():
            if f.type in ts and g not in words:
                words.append(g)
        rel = 'things go IN it' if f.kind == 'container' else 'things go ON it'
        tag = ' (%s)' % hints[f.id] if f.id in hints else ''
        lines.append('- %s: %s (called %s), %s, room %s, height %.2f m%s, %s' % (
            f.id, f.type.replace('_', ' '), ', '.join('"%s"' % w for w in words),
            f.kind, (f.room or 'unknown').replace('_', ' '), f.top_height, tag, rel))
    return '\n'.join(lines)


SYSTEM = """Convert a household robot command into goals using these items and places:

{vocab}

Rules:
- Return one goal per (item, place) pair in order.
  "the bottle and the milk on the table" -> two goals with the same place.
  "grab the jar and put it in the drawer" -> one goal ("it"/"them" refer to items named earlier).
- relation: "on"/"onto"/"on top of" -> "on"; "in"/"into"/"inside" -> "in"; otherwise "on" for a surface and "in" for a container.
- item / place: pick the closest matching id (the robot validates everything afterwards and asks the user if ambiguous).
- item_words / place_words: copy the user's exact words including qualifiers ("top drawer", "drawer 2", "table in the living room", "table next to the bed"). Copy pronouns as-is.
- needs_clarification: true only if goals is [] because the command does not ask to move any item (e.g. "what time is it"); otherwise false with question "" and options [].
"""


def schema(kb):
    item_id = {'type': 'string', 'enum': sorted(kb.items)} if kb.items else {'type': 'string'}
    place_id = {'type': 'string', 'enum': sorted(kb.furniture)} if kb.furniture else {'type': 'string'}
    goal = {'type': 'object',
            'properties': {'item_words': {'type': 'string'}, 'item': item_id,
                           'place_words': {'type': 'string'}, 'place': place_id,
                           'relation': {'type': 'string', 'enum': ['on', 'in']}},
            'required': ['item_words', 'item', 'place_words', 'place', 'relation']}
    return {'type': 'object',
            'properties': {'goals': {'type': 'array', 'items': goal},
                           'needs_clarification': {'type': 'boolean'},
                           'question': {'type': 'string'},
                           'options': {'type': 'array', 'items': {'type': 'string'}}},
            'required': ['goals', 'needs_clarification', 'question', 'options']}


def _post(path, body, timeout):
    req = urllib.request.Request(OLLAMA_URL + path, data=json.dumps(body).encode(),
                                 headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def ask_model(sentence, kb, timeout=None):
    global _warm
    if timeout is None:
        timeout = WARM_TIMEOUT if _warm else FIRST_TIMEOUT
    body = {'model': MODEL, 'stream': False, 'think': False, 'keep_alive': KEEP_ALIVE,
            'format': schema(kb), 'options': {'temperature': 0, 'num_ctx': 4096},
            'messages': [{'role': 'system', 'content': SYSTEM.format(vocab=vocabulary(kb))},
                         {'role': 'user', 'content': sentence}]}
    reply = _post('/api/chat', body, timeout)
    _warm = True
    try:
        return json.loads(reply['message']['content'])
    except (KeyError, TypeError, ValueError) as e:
        raise Invalid('not JSON: %s' % e)


def warm_up(block=False):
    def go():
        global _warm
        try:
            _post('/api/generate', {'model': MODEL, 'keep_alive': KEEP_ALIVE}, FIRST_TIMEOUT)
            _warm = True
        except Exception:
            pass
    if block:
        go()
    else:
        threading.Thread(target=go, daemon=True).start()


def _from_sentence(words, sentence):
    want = [w for w in re.findall(r'[a-z0-9_]+', words.lower()) if w not in STOP]
    have = set(re.findall(r'[a-z0-9_]+', sentence.lower()))
    return bool(want) and all(w in have for w in want)


def _check_item(g, sentence, kb):
    iw = re.sub(r'^\s*(the|a|an)\s+', '', g['item_words'].lower().strip())
    chosen = kb.items.get(g['item'])
    if chosen is None:
        raise Invalid('unknown item id %s' % g['item'])
    toks = re.findall(r'[a-z0-9_]+', iw)
    if toks and all(w in PRONOUNS for w in toks):
        if not any(re.search(r'\b%s\b' % re.escape(w), sentence.lower()) for w in ITEM_ALIASES.get(chosen.type, [])):
            raise Invalid('"%s" -> %s, but no %s is named' % (iw, chosen.id, chosen.type))
        return chosen.id
    if not _from_sentence(iw, sentence):
        raise Invalid('item words "%s" are not in the sentence' % iw)
    hit = _find_alias(iw, ITEM_ALIASES)
    if hit is None:
        if _find_alias(iw, FURNITURE_ALIASES):
            return Question('"%s" is furniture; I can only move items: %s.' % (iw, ', '.join(kb.items)), list(kb.items))
        return Question('I do not know an item called "%s".' % iw, list(kb.items))
    t = hit[0]
    items = kb.items_of_type(t)
    if not items:
        return Question('I have no %s in my knowledge base.' % t.replace('_', ' '))
    if len(items) > 1:
        return Question('Which %s?' % t.replace('_', ' '), [i.id for i in items])
    if items[0].id != chosen.id:
        return Question('By "%s" do you mean %s?' % (iw, items[0].id), [items[0].id, chosen.id])
    return chosen.id


def _check_place(g, sentence, kb):
    pw = re.sub(r'^\s*(the|a|an)\s+', '', g['place_words'].lower().strip())
    chosen = kb.furniture.get(g['place'])
    if chosen is None:
        raise Invalid('unknown place id %s' % g['place'])
    if not _from_sentence(pw, sentence):
        raise Invalid('place words "%s" are not in the sentence' % pw)
    m = re.search(r'\b(on top of|onto|on|into|inside|in)\s+(?:the\s+|a\s+)?%s\b' % re.escape(pw), sentence.lower())
    if m:
        rel = 'in' if m.group(1) in ('in', 'into', 'inside') else 'on'
    else:
        rel = g['relation']
    room_hit = _find_alias(pw, ROOMS)
    room = room_hit[0] if room_hit else None
    pw_no_room = re.sub(r'\b(in|of)\s+the\s+\w+(\s+room)?$', '', pw) if room else pw
    hit = _find_alias(pw_no_room, FURNITURE_ALIASES)
    if hit is None:
        if room:
            opts = [f.id for f in kb.furniture.values() if f.room == room]
            return Question('Where in the %s?' % room.replace('_', ' '), opts), rel
        return Question('I do not know a place called "%s".' % pw), rel
    f_type, alias = hit
    types = GENERIC.get(f_type, [f_type])
    cands = []
    for t in types:
        cands.extend(kb.furniture_of_type(t, room))
    if not cands:
        suffix = ' in the ' + room.replace('_', ' ') if room else ''
        return Question('I do not know a %s%s.' % (f_type.replace('_', ' '), suffix)), rel
    # Narrow by landmark room if another furniture piece is mentioned (e.g. "table next to the bed").
    rest = pw_no_room.replace(alias, ' ')
    marks = set()
    for t, ws in FURNITURE_ALIASES.items():
        if t in types:
            continue
        for w in ws:
            if re.search(r'\b%s\b' % re.escape(w), rest):
                for f in kb.furniture_of_type(t):
                    marks.add(f.room)
    near = [f for f in cands if f.room in marks]
    if near:
        cands = near
    wanted = 'container' if rel == 'in' else 'surface'
    fitting = [f for f in cands if f.kind == wanted]
    if not fitting:
        return Question('A %s is a %s, so I cannot put something %s it.'
                        % (cands[0].type.replace('_', ' '), cands[0].kind, rel)), rel
    if len(fitting) > 1:
        num = re.search(r'(?:\b|_)(\d+)\b', pw_no_room)
        if num:
            named = [f for f in fitting if f.id.rsplit('_', 1)[-1] == num.group(1)]
            if named:
                fitting = named
        elif re.search(r'\b(top|upper|highest)\b', pw_no_room):
            fitting = [max(fitting, key=lambda f: f.top_height)]
        elif re.search(r'\b(bottom|lower|lowest)\b', pw_no_room):
            fitting = [min(fitting, key=lambda f: f.top_height)]
    if len(fitting) > 1:
        opts = ['%s (%s)' % (f.id, (f.room or 'unknown room').replace('_', ' ')) for f in fitting]
        return Question('There are %d places that match "%s". Which one?' % (len(fitting), pw), opts), rel
    if fitting[0].id != chosen.id:
        return Question('By "%s" do you mean %s?' % (pw, fitting[0].id), [fitting[0].id, chosen.id]), rel
    return chosen.id, rel


def check(answer, sentence, kb):
    goals = answer.get('goals') if isinstance(answer, dict) else None
    if not isinstance(goals, list):
        raise Invalid('bad answer: %r' % (answer,))
    if not goals:
        if answer.get('needs_clarification'):
            q = (answer.get('question') or '').strip() or 'Can you say that differently?'
            return Question(q, [str(o) for o in answer.get('options') or []])
        raise Invalid('no goals and no question')
    out = []
    for g in goals:
        if g.get('relation') not in ('on', 'in'):
            raise Invalid('bad relation %r' % g.get('relation'))
        iid = _check_item(g, sentence, kb)
        if isinstance(iid, Question):
            return iid
        place = _check_place(g, sentence, kb)
        if isinstance(place[0], Question):
            return place[0]
        fid, rel = place
        goal = (rel, iid, fid)
        if goal not in out:
            out.append(goal)
    items = [i for _, i, _ in out]
    for i in set(items):
        if items.count(i) > 1:
            return Question('%s cannot go to two places. Where should it go?' % i,
                            [f for _, j, f in out if j == i])
    return out


def translate(sentence, kb, log=None):
    say = log or (lambda msg: None)
    t0 = time.time()
    try:
        result = check(ask_model(sentence, kb), sentence, kb)
        say('translator: %s answered in %.1f s' % (MODEL, time.time() - t0))
        return result
    except Invalid as e:
        say('translator: %s answer rejected (%s)' % (MODEL, e))
        return Question('I could not turn that into a goal. Can you say it differently?')
    except (urllib.error.URLError, OSError, ValueError, KeyError) as e:
        say('translator: Ollama unavailable (%s: %s)' % (type(e).__name__, e))
        return Question('The language model is not available. Start Ollama and try again.')


def main():
    import sys
    from .kb import KnowledgeBase
    kb = KnowledgeBase.load(sys.argv[1])
    print(translate(' '.join(sys.argv[2:]), kb, log=print))


if __name__ == '__main__':
    main()
