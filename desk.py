"""Cluebell's dialogue and verification desk. No network access or speech dependencies."""
import json
import math
import re
import secrets
import sqlite3
import time
from collections import Counter, defaultdict
from pathlib import Path

# Deliberately confusable synthetic inventory. Staff must check evidence privately.
ROWS = """
A01 backpack black star library zipper
A02 backpack black star cafe buckle
A03 backpack black moon library buckle
A04 backpack black moon cafe zipper
A05 backpack black heart library zipper
A06 backpack black heart cafe buckle
A07 backpack blue star station zipper
A08 backpack blue star library zipper
A09 backpack blue star park buckle
B01 bottle blue tree cafe straw
B02 bottle blue flower cafe flip
B03 bottle blue bird cafe twist
B04 bottle red flower library twist
B05 bottle red flower station straw
U01 umbrella green stripes station hook
U02 umbrella green dots station straight
U03 umbrella green dots park hook
U04 umbrella yellow stripes library straight
"""
FIELDS = ("kind", "color", "mark", "place", "feature")
ITEMS = {key: dict(zip(FIELDS, values)) for key, *values in
         (line.split() for line in ROWS.strip().splitlines())}
VOCAB = {
    "kind": "backpack bottle umbrella wallet keys suitcase phone laptop jacket",
    "color": "black blue green yellow purple pink gray white orange brown red silver gold",
    "mark": "moon star heart tree flower bird dots stripes sun cat dog circle triangle plain",
    "place": "station library cafe park bus train hotel school airport theater museum",
    "feature": "zipper buckle straw flip twist straight hook",
}
ALIASES = {"train station": "station", "bus station": "station", "back pack": "backpack", "rucksack": "backpack", "knapsack": "backpack",
           "water bottle": "bottle", "coffee shop": "cafe", "café": "cafe",
           "grey": "gray", "zip": "zipper", "stars": "star", "hearts": "heart",
           "flowers": "flower", "striped": "stripes", "spotted": "dots",
           "curved": "hook", "hooked": "hook", "screw": "twist", "navy": "blue",
           # The bounded recognizer can hear "change" as the in-vocabulary
           # pattern word "plain" in this otherwise impossible phrase.
           "plain the color": "change the color"}
LOOKUP = {value: field for field, words in VOCAB.items() for value in words.split()}
QUESTIONS = {
    "kind": "What did you lose?",
    "color": "What was the main color?",
    "mark": "What picture or pattern would you recognize on it?",
    "place": "Where do you last remember having it?",
}
DETAIL = {"backpack": "How does the bag close?", "bottle": "What kind of lid was on it?",
          "umbrella": "What shape was the handle?"}
FIELD_LABELS = {"kind": "item", "color": "color", "mark": "pattern",
                "place": "last-seen location", "feature": "detail"}
# These requests are intentionally narrow. They let a caller reopen one clue
# without treating a field name ("color", "location") as the clue itself.
FIELD_TARGETS = {
    "kind": r"(?:item|thing|object|type)",
    "color": r"(?:color|colour)",
    "mark": r"(?:pattern|picture|patch|sticker|symbol)",
    "place": r"(?:place|location|last\s+seen|where(?:\s+i\s+(?:left|had|saw))?)",
    "feature": r"(?:detail|lid|handle|closure)",
}
GREETING = "Hi, I'm Clue Bell, the lost and found AI. No personal details, please. What did you lose?"
DIGITS = "zero one two three four five six seven eight nine".split()

# Original tiny supervised corpus. The model handles paraphrases independently of
# item matching, which must preserve hard negatives and remain auditable.
TRAINING = {
    "repeat": ["repeat", "repeat that", "say it again", "can you say that again",
               "what was my number", "read the code again", "repeat the reference",
               "i missed that", "one more time", "say it slower"],
    "skip": ["skip", "pass", "i have no idea", "i am not sure", "i don't know",
             "i can't remember", "i do not remember", "no clue", "i forgot", "can't recall"],
    "help": ["help", "what can you do", "how does this work", "what do you mean",
             "what should i say", "give me a hint", "tell me what you have", "list the items"],
    "staff": ["staff", "a human please", "get me a person", "talk to the desk",
              "i want to speak to someone", "can a person help", "manual review", "operator"],
    "reset": ["start over", "begin again", "reset", "new item", "try from scratch",
              "let's start again", "different item", "restart"],
    "end": ["goodbye", "bye", "hang up", "stop", "end the call", "cancel", "no thanks", "i am done"],
    "other": ["yes", "no", "hello", "no that's wrong", "i lost it", "my bag", "there was a sticker",
              "i mean", "it's a", "wait actually", "it has", "sorry", "i left it near", "that is correct"]
}

def normalize(text):
    text = text.replace("’", "'")
    for source, target in ALIASES.items():
        text = re.sub(r"\b" + source + r"\b", target, text.lower())
    return " ".join(re.findall("[a-z]+", text.replace("'", "")))


class Intent:
    """Laplace-smoothed multinomial naive Bayes over words and adjacent pairs."""
    @staticmethod
    def tokens(text):
        words = normalize(text).split()
        return words + [a + "_" + b for a, b in zip(words, words[1:])]

    def __init__(self, training):
        self.counts = {k: Counter(t for ex in examples for t in self.tokens(ex))
                       for k, examples in training.items()}
        self.vocab = set().union(*self.counts.values())

    def predict(self, text):
        features = [w for w in self.tokens(text) if w in self.vocab]
        scores = {k: sum(math.log((c[w]+0.2)/(c.total()+0.2*len(self.vocab)))
                         for w in features) for k, c in self.counts.items()}
        first, second = sorted(scores, key=scores.get, reverse=True)[:2]
        return first if scores[first] - scores[second] > 1.0 else "other"


YES = {"yes", "yeah", "yes please", "yeah please", "yes that is correct", "yeah that is correct",
       "yes thats right", "yeah thats right", "yes correct", "yes thats correct"}
MODEL = Intent(TRAINING)
GRAMMAR = list(VOCAB.values()) + [a for a in ALIASES if a.isascii()] + [
    "just please", "guess please", "yes that isn't correct", "yeah that isn't correct",
    "yes it isn't correct", "yeah it isn't correct", "yes that is not correct",
    "yes please", "no do not send it", "don't send it to the desk", "don't save that",
    "please don't file it", "i don't want you to send that", "i don't want to submit it",
    "i want to change the color", "i need to change the color", "can i change the color",
    "i want to change the location", "the color is wrong", "the location is wrong",
    "the pattern is wrong", "change where i last had it", "the item is wrong",
    "a moon", "a star",
    "i do not consent", "i don't consent", "i withdraw my consent", "withdraw my consent",
    "incorrect", "that's incorrect", "that is incorrect", "no that's incorrect", "no that is incorrect",
    "cancel my request", "cancel the report", "cancel my report",
    "cancel that actually", "cancel that actually blue", "please cancel that actually",
    "change the color of the item to blue", "change the color of my item to blue",
    "there was a laptop in it", "inside it", "it contained", "a red star",
    "i lost a black backpack near the cafe", "i left my water bottle at the library",
    "there is a sticker on it", "it has a patch", "actually i mean a", "sorry i meant",
    "that's correct", "that is correct", "no there was a", "no at the",
    "i don't know the color but it has a", "or", "nor", "and", "i don't have a", "there was no", "there isn't a", "without a", "wasn't a", 
    "there weren't any", "there aren't any", "hasn't got a", "there was no picture of a",
    "it never had", "i didn't mean", "it doesn't have any", "i don't remember a",
    "wait it was not", "no i was wrong", "yes that is correct", "yeah thats right",
    "the main color is", "no", "yes", "correct", "yeah", "picture of a", "next to",
    "no it is a", "the handle is", "a lid", "it closes with a", "outside by", "[unk]"
] + [ex for samples in TRAINING.values() for ex in samples]


def evidence(text):
    """Extract explicit claims. A conflict needs a correction or clarification."""
    values = defaultdict(set)
    negatives = defaultdict(set)
    negate = replace = False
    skipped = set()
    uncertain = defaultdict(set)
    # A transcribed "no star" is a denial. Typed punctuation or a clause
    # ("no, moon", "no it was a moon") explicitly introduces a correction.
    text = re.sub(r"^\s*no[,!.]+\s*(?=\w)", "actually ", text, flags=re.I)
    text = re.sub(r"\bsure[,!.]+", "sure but", text, flags=re.I)
    clean = normalize(text)
    # Negated sight of one's own missing item describes a loss, not
    # denial of its attributes. Limit this exception to a named possession.
    missing = re.match(r"^(?:i |we )?(?:havent|hadnt|have not|had not) "
                       r"(?:seen|found|located) (?:my|our) (.+)$", clean)
    if missing and any(LOOKUP.get(w) == "kind" for w in missing[1].split()):
        clean = missing[1]
    # Convert a negated depiction into an explicit denial so intervening
    # modifiers trigger clarification instead of an affirmative claim.
    clean = re.sub(r"\bno (?:picture|pattern|patch|sticker) of (?:an? |the )?", "without ", clean)
    named = {"color": "color", "colour": "color", "picture": "mark", "pattern": "mark",
             "location": "place", "place": "place", "lid": "feature", "handle": "feature"}
    def omit(match):
        if match[1] in named:
            skipped.add(named[match[1]])
            return " "
        return " uncertain "
    clean = re.sub(r"\b(?:dont|do not|cant|cannot) (?:know|remember|recall)(?: the)?"
                   r"(?: (color|colour|picture|pattern|location|place|lid|handle))?\b", omit, clean)
    words = clean.split()
    doubtful = False
    for index, word in enumerate(words):
        next_word = words[index+1] if index+1 < len(words) else None
        if word in ("but", "however", "actually", "instead"):
            replace = word in ("actually", "instead")
            doubtful = negate = False
        elif word == "uncertain":
            doubtful = True
        elif word == "no":
            # "no it was blue" is a repair. "no blue" could also be a denial.
            negate = next_word in LOOKUP
            if next_word in ("sticker", "patch", "pattern", "picture"):
                skipped.add("mark")
        elif word in ("not", "isnt", "wasnt", "arent", "werent", "hasnt", "havent", "hadnt",
                      "without", "dont", "doesnt", "didnt", "never"):
            negate = True
        elif word in ("mean", "meant", "sorry") and not negate:
            replace = True
        elif word in LOOKUP:
            key = LOOKUP[word]
            if doubtful:
                uncertain[key].add(word)
            elif negate:
                negatives[key].add(word)
            else:
                if replace:
                    values[key].clear()
                values[key].add(word)
            replace = False
            negate = negate and next_word in ("or", "and", "nor")
        elif negate and word not in ("a", "an", "the", "have", "at", "in", "near", "or", "and", "nor"):
            # Complex negative verb phrases are intentionally out of scope.
            doubtful = True
            negate = False
    return values, negatives, skipped, uncertain


WITHDRAW = re.compile(r"\b(?:do not|dont|never)(?: want(?: you)? to)? "
                      r"(?:send|file|submit|save|forward|share)\b")
CONSENT_WITHDRAW = re.compile(r"\b(?:do not|dont) consent\b|\bwithdraw (?:my )?consent\b")
COMMAND = r"(cancel|stop|hang up|goodbye|bye|end the call)\b"


def call_command(text):
    """Resolve direct instructions before conflicting evidence or model guesses."""
    head = re.match(r"^(?:please )?" + COMMAND, text)
    if head:
        # A cue alone ("cancel that, actually") still ends the call.
        # With more words, let the tail check catch a retraction such as
        # "actually don't cancel", and let the dialogue handle repairs.
        repair = head[1] in ("cancel", "stop") and re.match(
            r" (?:(?:that|sorry|no|wait) )*(?:actually|i mean|i meant|it was|it is|its|instead)(?= \w)",
            text[head.end():])
        if not repair:
            return "end"
    tail = re.search(r"\b" + COMMAND + r"(?: (?:my |the |this )?(?:report|request|call|phone|it))?"
                     r"(?: please| now| yet| thanks| thank you)*$", text)
    if tail:
        before = text[:tail.start()].strip()
        if re.search(r"\b(?:dont|didnt|not|never)(?: want(?: you)? to| mean to| to)?$", before):
            return "continue"
        if tail[1] == "stop" and before:
            previous = before.split()[-1]
            if previous in ("my", "our", "your", "last", "next", "the", "a") or LOOKUP.get(previous) == "place":
                return "continue"
        return "end"
    return "repair" if head else None


def requested_fields(text):
    """Return clue fields explicitly reopened by the caller.

    A bare field word is not enough: callers can mention a location while
    describing an item. Require a correction verb or an explicit "wrong"
    phrase so ordinary clues keep their existing parsing behavior. The
    negative guard prevents "don't change the color" from becoming an edit.
    """
    if re.search(r"\b(?:dont|do not|never|didnt mean to|did not mean to)(?: want(?: you)? to)? "
                 r"(?:change|correct|fix|update|edit|replace|redo)\b", text):
        return []
    fields = []
    request = r"\b(?:please\s+)?(?:(?:i|we)\s+(?:want|need|would\s+like)\s+to\s+|(?:can|could)\s+i\s+)?"
    verbs = r"(?:change|fix|update|edit|replace|redo)"
    for field, base in FIELD_TARGETS.items():
        target = rf"(?:my\s+|the\s+)?{base}"
        direct = rf"{request}{verbs}\s+{target}\b"
        # "correct" is only a request when it is followed by an article;
        # this avoids treating "that's the correct color" as an edit.
        direct += rf"|{request}correct\s+(?:the|my)\s+{base}\b"
        error = rf"\b{target}\s+(?:is|was|seems?)\s+(?:wrong|incorrect|not\s+right)\b"
        error += rf"|\b(?:got|gave|said|reported)\s+{target}\s+wrong\b"
        if re.search(direct, text) or re.search(error, text):
            fields.append(field)

    # "change the color and the pattern" has one verb but two targets.
    # Once a correction request is found, include every named target after
    # that verb so no stale clue survives the multi-field repair.
    verb_match = re.search(r"\b(?:change|correct|fix|update|edit|replace|redo)\b", text)
    if verb_match and fields:
        suffix = text[verb_match.end():]
        # "Color of the item" describes one clue. Keep "and the item"
        # as a separate target, since changing the item resets all clues.
        suffix = re.sub(rf"\b(?:of|on|for) (?:(?:the|my|this|that|our|an) )?{FIELD_TARGETS['kind']}\b",
                        " ", suffix)
        for field, base in FIELD_TARGETS.items():
            if re.search(rf"\b(?:my\s+|the\s+)?{base}\b", suffix) and field not in fields:
                fields.append(field)
    return fields


def requested_field(text):
    """Compatibility helper for callers interested in the first field."""
    fields = requested_fields(text)
    return fields[0] if fields else None


def disputed_fields(text, claims, denied, facts, repair):
    """Stage an ambiguous edit as one unit. Never apply only part of it."""
    touched = set(claims) | set(denied)
    if not touched or repair:
        return touched
    if denied and (("unk" in text.split()) or (claims and len(touched) > 1)):
        return touched
    if text.startswith("no ") and denied:
        for field, values in denied.items():
            if field in facts and facts[field] not in values:
                return touched
    return set()


class Desk:
    """Separate, local staff workflow. A reference is a locator, never proof."""
    def __init__(self, path=":memory:"):
        self.db = sqlite3.connect(path)
        self.db.execute("CREATE TABLE IF NOT EXISTS cases (ref TEXT PRIMARY KEY, expires INTEGER, facts TEXT, possible TEXT)")

    def purge(self):
        with self.db:
            self.db.execute("DELETE FROM cases WHERE expires<=?", (int(time.time()),))

    def save(self, facts, possible):
        self.purge()
        with self.db:
            for _ in range(10):
                code = str(100000 + secrets.randbelow(900000))
                if self.db.execute("INSERT OR IGNORE INTO cases VALUES(?,?,?,?)",
                                   (code, int(time.time())+86400, json.dumps(facts), possible)).rowcount:
                    return code
        raise RuntimeError("No available reference")

    def read(self, ref):
        self.purge()
        row = self.db.execute("SELECT facts, possible FROM cases WHERE ref=?", (ref,)).fetchone()
        return {"reported": json.loads(row[0]), "possible": row[1], "status": "needs staff verification"} if row else None

    def close(self):
        self.db.close()


class Call:
    def __init__(self, desk):
        self.desk = desk
        self.facts = {}
        self.skipped = set()
        self.blocked = set()
        self.disputed = set()
        self.stage = "kind"
        self.last = GREETING
        self.ref = None
        self.intent = "welcome"
        self.summary = None

    @property
    def matches(self):
        return [code for code, row in ITEMS.items() if
                all(row[f] == v for f, v in self.facts.items())]

    def next_question(self):
        for field in FIELDS:
            if field in self.disputed:
                return field
        pool = self.matches
        if "kind" not in self.facts:
            return "kind"
        if self.facts["kind"] not in DETAIL or "manual" in self.blocked:
            return "review"
        if len(self.facts) >= 4 and "mark" in self.facts:
            return "review"

        def entropy(field):
            counts = Counter(ITEMS[key][field] for key in pool)
            return sum(-n/len(pool)*math.log2(n/len(pool)) for n in counts.values())

        choices = [f for f in ("mark", "place", "color", "feature")
                   if f not in self.facts and f not in self.skipped and f not in self.blocked]
        return max(choices, key=entropy) if choices else "review"

    def review(self):
        if self.disputed:
            # A manual fallback must omit every disputed detail.
            for field in self.disputed:
                self.facts.pop(field, None)
            self.disputed.clear()
        self.stage = "review"
        summary = ", ".join(self.facts[k] for k in FIELDS if k in self.facts)
        if summary:
            self.summary = "I heard " + summary + ". Shall I send that to the desk? Say yes, or correct me."
        else:
            self.summary = "I can leave a general request for staff. Say yes, or describe your item."
        return self.summary

    def respond(self, text, *, played=True):
        if self.stage == "end":
            return self.last
        # The socket enforces the wall-clock limit. No turn budget can
        # expire between a readback and consent, or during receipt replay.
        if self.stage == "review" and normalize(text) in YES and (not played or self.last != self.summary):
            self.summary = "Please wait until I finish reading, then say yes. " + self.review()
            self.last = self.summary
        else:
            self.last = self._reply(text)
        return self.last

    def _reply(self, text):
        claims, denied, skipped, uncertain = evidence(text)
        text = normalize(text)
        command = call_command(text)
        if command == "end" or WITHDRAW.search(text) or CONSENT_WITHDRAW.search(text):
            if self.ref and re.search(r"\bcancel\b", text):
                # A bare cancel still ends the call. Do not imply that it
                # also removed the report that staff already received.
                if re.search(r"\bcancel$", text):
                    self.intent = self.stage = "end"
                    return "Your report is still at the desk. Please ask staff to cancel it. Goodbye."
                self.intent = "staff"
                if re.search(r"\bcancel (?:my |the |this )?(?:report|request)\b", text):
                    return "I can't cancel an existing request. Please ask staff at the desk. " + self.receipt()
                return self.staff_correction()
            if self.ref and command != "end":
                self.intent = "staff"
                return self.staff_correction()
            self.intent = self.stage = "end"
            return "Thanks for calling. Goodbye."
        # A color modifying the requested motif is not an item repaint.
        # Limit this rule to a direct pattern answer, never a general edit.
        if (self.stage == "mark" and set(claims) == {"mark", "color"} and
                re.fullmatch(r"(?:(?:it has |it had |there is )?a )?\w+ \w+(?: on it)?", text) and
                any(f"{color} {mark}" in text for color in claims["color"] for mark in claims["mark"])):
            del claims["color"]
        # A second object described as contents is not an item switch.
        if (not self.ref and self.facts.get("kind") and claims.get("kind") and
                self.facts["kind"] not in claims["kind"] and
                re.search(r"\b(?:in it|inside it|it contained|in the bag|inside the bag|inside$)\b", text)):
            self.intent = "clarify"
            prefix = "I'll keep the " + self.facts["kind"] + " as the lost item. Please leave out the contents. "
            if self.stage == "review":
                self.summary = prefix + self.review()
                return self.summary
            return prefix + self.question()
        targets = requested_fields(text)
        # A field request without a replacement is a safe, explicit repair:
        # clear just that clue and ask for it again. If a value is present in
        # the same utterance ("change the color to blue"), normal evidence
        # parsing below handles the replacement atomically instead.
        if (targets and not (denied or skipped or uncertain) and
                (len(targets) > 1 or not (set(targets) & set(claims)))):
            if self.ref:
                self.intent = "staff"
                return self.staff_correction()
            # Don't silently retain an old value when a request for one
            # field also disputes a second. Recheck both in separate turns.
            for field, values in claims.items():
                if field not in targets and values != {self.facts.get(field)}:
                    targets.append(field)
            if "kind" in targets:
                # A new item can invalidate every old clue. Start that
                # description cleanly so stale facts cannot affect matching.
                self.facts.clear()
                self.skipped.clear()
                self.blocked.clear()
                self.disputed.clear()
            else:
                for target in targets:
                    self.facts.pop(target, None)
                    self.skipped.discard(target)
                    self.blocked.discard(target)
                    self.disputed.discard(target)
            self.disputed.update(targets)
            self.blocked.update(targets)
            self.stage = self.next_question()
            self.intent = "clarify"
            if len(targets) == 1:
                prompt = "Okay, let's revisit the " + FIELD_LABELS[targets[0]] + ". "
            else:
                prompt = "Okay, let's revisit those clues one at a time. "
            return prompt + self.question() + " Or say skip."
        if uncertain or disputed_fields(text, claims, denied, self.facts, command == "repair"):
            if self.ref:
                self.intent = "staff"
                return self.staff_correction()
            # Treat this utterance as a single pending edit. Remove any
            # explicitly disputed value, preserve unrelated evidence, and
            # require one new answer per field before enabling a read-back.
            touched = set(claims) | set(denied) | set(uncertain) | skipped
            self.disputed.update(touched)
            self.blocked.update(touched)
            for field in touched:
                if self.facts.get(field) in (uncertain.get(field, set()) | denied.get(field, set())):
                    self.facts.pop(field, None)
            self.stage = self.next_question()
            self.intent = "clarify"
            return "Let's check one detail at a time. " + self.question() + " Or say skip."
        if self.stage == "review" and text in YES:
            intent = "confirm"
        elif text in ("help", "staff", "repeat", "skip"):
            intent = text
        else:
            intent = "describe" if command or claims or denied or skipped else MODEL.predict(text)
        self.intent = intent
        if intent == "end":
            self.stage = "end"
            return "Thanks for calling. Goodbye."
        if intent == "repeat":
            return self.last
        if self.ref:
            return self.staff_correction()
        if intent == "reset":
            self.__init__(self.desk)
            return "Starting fresh. What did you lose?"
        if intent == "help":
            return "Describe it in your own words. I keep found items private. You can say skip, repeat, or staff."
        if intent == "staff":
            self.blocked.add("manual")
            return self.review()
        if self.stage == "review" and text in YES:
            options = self.matches
            strong = not self.blocked and len(options) == 1 and len(self.facts) >= 4 and "mark" in self.facts and "kind" in self.facts
            self.ref = self.desk.save(self.facts, options[0] if strong else None)
            self.stage = "receipt"
            return self.receipt()
        if self.stage == "review" and (text.startswith("no") or "wrong" in text) and not claims and not denied:
            return "What should I change? Or say start over."
        if intent == "skip":
            if self.stage in FIELDS:
                self.skipped.add(self.stage)
                if self.stage in self.disputed:
                    self.facts.pop(self.stage, None)
                    self.disputed.remove(self.stage)
            if self.stage in ("kind", "review"):
                self.blocked.add("manual")
                return self.review()
        elif not claims and not denied and not skipped:
            if self.stage == "review":
                return self.review()
            return "I missed that. " + self.question() + " Or say skip."

        old_kind = self.facts.get("kind")
        changed_kind = old_kind and (
            old_kind in denied.get("kind", set()) or
            "kind" in claims and claims["kind"] != {old_kind}
        )
        if changed_kind:
            self.facts.clear()
            self.skipped.clear()
            self.blocked.clear()
            self.disputed.clear()
        for field in skipped:
            self.disputed.discard(field)
            self.facts.pop(field, None)
            self.skipped.add(field)
        for field, values in denied.items():
            if self.facts.get(field) in values or field not in claims and field not in self.facts:
                self.facts.pop(field, None)
                self.blocked.add(field)
        correction = bool(changed_kind)
        conflict = None
        for field, values in claims.items():
            if len(values) != 1 or values & denied[field]:
                self.facts.pop(field, None)
                self.blocked.add(field)
                conflict = conflict or field
                continue
            value = next(iter(values))
            if field in self.facts and self.facts[field] != value:
                correction = True
            self.facts[field] = value
            self.blocked.discard(field)
            self.disputed.discard(field)
            self.skipped.discard(field)
        if conflict:
            self.stage = conflict
            return "I heard conflicting details. " + self.question()
        prefix = "Thanks, I've changed that. " if correction else ""
        self.stage = self.next_question()
        if self.stage == "review":
            self.summary = prefix + self.review()
            return self.summary
        return prefix + self.question()

    def question(self):
        return QUESTIONS.get(self.stage, DETAIL.get(self.facts.get("kind"), "What detail should I change?"))

    def staff_correction(self):
        return "Your request is already at the desk. Please tell staff what changed. " + self.receipt()

    def receipt(self):
        spoken = ", ".join(DIGITS[int(n)] for n in self.ref)
        return ("Your desk reference is " + spoken + ". Staff must verify ownership in person. "
                "Say repeat for the number, or goodbye.")


if __name__ == "__main__":
    import sys
    desk = Desk(Path(__file__).with_name("desk.sqlite"))
    print(desk.read(sys.argv[1]) or "Reference unavailable")
    desk.close()
