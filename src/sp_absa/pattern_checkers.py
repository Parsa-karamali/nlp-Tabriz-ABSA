"""Rule-based syntactic pattern checkers for SP-ABSA (Table I of the paper).

Every checker is an independent, reusable function accepting an aspect token
(the root of the matched aspect span) and a candidate attribute token. The six
patterns are:

1. Noun-Verb-Adjective      (``check_nva_acomp``)
2. Verb-Adjective-Noun      (``check_van_amod``)
3. Noun-Verb-Adverb         (``check_nva_advmod``)
4. Verbless Fragment        (``check_verbless_an_na``)
5. Conjoined Attributes     (``check_conjoined_attribute``)
6. Verb-Object Relation     (``check_verb_dobj_advmod``)
"""

from __future__ import annotations

from typing import Any, Callable, List, Optional, Tuple

from config import (
    NEGATION_WORDS,
    PATTERN_CONJOINED,
    PATTERN_NAMES,
    PATTERN_NVA,
    PATTERN_NVA_ADV,
    PATTERN_VAN,
    PATTERN_VERB_OBJECT,
    PATTERN_VERBLESS,
)

PatternChecker = Callable[[Any, Any], bool]

# spaCy v3 uses ``dobj`` for direct objects; ``obj`` appears in some models.
DIRECT_OBJECT_DEPS = {"dobj", "obj"}
# Nominal positions that can host an adjectival modifier in a VAN structure:
# "It is a beautiful keyboard" (attr), "It has a beautiful keyboard" (dobj),
# "with a beautiful keyboard" (pobj), "I found it a beautiful keyboard" (oprd).
VAN_OBJECT_DEPS = {"attr", "dobj", "pobj", "obj", "oprd", "dative"}
SUBJECT_DEPS = {"nsubj", "nsubjpass"}

# Sentence-level discourse adverbs that are never opinion attributes of a verb.
DISCOURSE_ADVERBS = {
    "however", "therefore", "moreover", "furthermore", "meanwhile",
    "otherwise", "instead", "though", "although", "also", "too", "then",
    "thus", "hence", "besides", "anyway", "finally", "first", "second", "now",
}
# Verbs that express possession/linking rather than an opinion relation. They
# must not become the "verb-as-attribute" fallback of Verb-Object Relation
# (e.g. "It has a beautiful keyboard" must yield "beautiful", not "has").
NON_OPINION_VERBS = {
    "be",
    "have",
    "do",
    "get",
    "make",
    "include",
    "contain",
    "possess",
    "offer",
    "provide",
    "feature",
    "come",
    "go",
    "become",
    "seem",
    "appear",
}


# ---------------------------------------------------------------------------
# Shared dependency helpers
# ---------------------------------------------------------------------------
def subject_verb(aspect: Any) -> Optional[Any]:
    """Return the verb/AUX whose subject is ``aspect`` (or its conjunct head).

    Handles coordinated subjects such as "The screen and keyboard are great":
    ``keyboard`` is a ``conj`` of the ``nsubj`` ``screen``; both share ``are``.
    """
    if aspect.dep_ in SUBJECT_DEPS:
        verb = aspect.head
        if verb is not None and verb.pos_ in {"VERB", "AUX"}:
            return verb
    if aspect.dep_ == "conj":
        head = aspect.head
        if head is not None and head.dep_ in SUBJECT_DEPS:
            verb = head.head
            if verb is not None and verb.pos_ in {"VERB", "AUX"}:
                return verb
    return None


def subject_predicate(aspect: Any) -> Optional[Any]:
    """Return the predicate head whose subject is ``aspect`` (or conjunct).

    Unlike :func:`subject_verb` this works for any predicate part of speech, so
    it also covers spaCy's occasional analysis of a predicative adjective as a
    ROOT (e.g. "The screen is dim and blurry").
    """
    if aspect.dep_ in SUBJECT_DEPS:
        head = aspect.head
        if head is not None and head != aspect:
            return head
    if aspect.dep_ == "conj":
        conj_head = aspect.head
        if conj_head is not None and conj_head.dep_ in SUBJECT_DEPS:
            pred = conj_head.head
            if pred is not None and pred != conj_head:
                return pred
    return None


def direct_object_verb(aspect: Any) -> Optional[Any]:
    """Return the verb of which ``aspect`` is a direct object (or its conjunct).

    Handles "The update drains the battery and the screen": ``screen`` is a
    conjunct of the direct object ``battery``.
    """
    if aspect.dep_ in DIRECT_OBJECT_DEPS:
        verb = aspect.head
        if verb is not None and verb.pos_ == "VERB":
            return verb
    if aspect.dep_ == "conj":
        head = aspect.head
        if head is not None and head.dep_ in DIRECT_OBJECT_DEPS:
            verb = head.head
            if verb is not None and verb.pos_ == "VERB":
                return verb
    return None


def _van_carrier(aspect: Any) -> Optional[Any]:
    """Return the noun carrying an adjectival modifier for a VAN structure."""
    if aspect.dep_ in VAN_OBJECT_DEPS:
        return aspect
    if aspect.dep_ == "conj" and aspect.head is not None and aspect.head.dep_ in VAN_OBJECT_DEPS:
        return aspect.head
    return None


def _sentence_has_verb(token: Any) -> bool:
    return any(tok.pos_ in {"VERB", "AUX"} for tok in token.sent)


def _is_verb_advmod_of(token: Any, verb: Any) -> bool:
    """True when ``token`` is a non-negation adverbial modifier of ``verb``."""
    return (
        token.dep_ == "advmod"
        and token.head == verb
        and token.lower_ not in NEGATION_WORDS
        and not token.lower_.endswith("n't")
    )


# ---------------------------------------------------------------------------
# 1. Noun-Verb-Adjective
# ---------------------------------------------------------------------------
def check_nva_acomp(aspect: Any, attr: Any) -> bool:
    """Check Noun-Verb-Adjective, e.g. "The screen is bright."

    Pattern: aspect --nsubj--> verb/AUX <--acomp-- attribute (ADJ).
    """
    if attr.dep_ != "acomp" or attr.pos_ != "ADJ":
        # spaCy occasionally parses a predicative adjective as a ROOT ADJ with
        # the auxiliary (``auxpass``/``cop``) as its child and the subject
        # attached directly to the adjective (e.g. "The screen is dim and
        # blurry"). Accept that analysis only for a root adjective predicate.
        if attr.pos_ == "ADJ" and attr.dep_ == "ROOT" and attr.head == attr:
            pred = subject_predicate(aspect)
            return pred == attr
        return False
    verb = attr.head
    if verb is None or verb.pos_ not in {"VERB", "AUX"}:
        return False
    return subject_verb(aspect) == verb


# ---------------------------------------------------------------------------
# 2. Verb-Adjective-Noun
# ---------------------------------------------------------------------------
def check_van_amod(aspect: Any, attr: Any) -> bool:
    """Check Verb-Adjective-Noun, e.g. "It has a beautiful keyboard."

    Pattern: attribute --amod--> aspect noun in an object/attribute position
    (``attr``, ``dobj``, ``pobj``, ...). The verb is implicit in that position.
    """
    if attr.dep_ != "amod" or attr.pos_ not in {"ADJ", "NOUN", "VERB"}:
        return False
    # Direct object/attribute noun: the adjective must modify this very noun.
    if aspect.dep_ in VAN_OBJECT_DEPS:
        return attr.head == aspect
    # Conjunct noun ("a beautiful screen and keyboard" / "a great screen and a
    # poor keyboard"). A conjunct accepts (a) its own adjective modifier, or
    # (b) the shared adjective that modifies the first conjunct, but only when
    # the conjunct has no adjective of its own (otherwise "poor keyboard" would
    # also be paired with "great").
    if (
        aspect.dep_ == "conj"
        and aspect.head is not None
        and aspect.head.dep_ in VAN_OBJECT_DEPS
    ):
        if attr.head == aspect:
            return True
        if attr.head == aspect.head:
            has_own_adjective = any(
                child is not aspect and child.dep_ == "amod" and child.pos_ == "ADJ"
                for child in aspect.children
            )
            return not has_own_adjective
    return False


# ---------------------------------------------------------------------------
# 3. Noun-Verb-Adverb
# ---------------------------------------------------------------------------
def check_nva_advmod(aspect: Any, attr: Any) -> bool:
    """Check Noun-Verb-Adverb, e.g. "Software works flawlessly."

    Pattern: aspect --nsubj--> verb <--advmod-- attribute (ADV).

    The verb must not have a direct object. In "The new update drains the
    battery life too quickly" the adverb characterises the verb-object
    relation with "battery life" and is handled by the Verb-Object rule
    instead (paper Example 3); the update is the agent, not the opinion target.
    """
    if attr.pos_ != "ADV" or attr.dep_ != "advmod":
        return False
    if attr.lower_ in NEGATION_WORDS or attr.lower_.endswith("n't"):
        return False
    if attr.lower_ in DISCOURSE_ADVERBS:
        return False
    verb = attr.head
    # The pattern is Noun-Verb-Adverb with a lexical verb (not a copula). An
    # AUX head would capture sentence adverbs such as "however" in "The price
    # is high; however, the performance is excellent" as opinions.
    if verb is None or verb.pos_ != "VERB":
        return False
    if any(child.dep_ in DIRECT_OBJECT_DEPS for child in verb.children):
        return False
    return subject_verb(aspect) == verb


# ---------------------------------------------------------------------------
# 4. Verbless Fragment
# ---------------------------------------------------------------------------
def check_verbless_an_na(aspect: Any, attr: Any) -> bool:
    """Check Verbless Fragment, e.g. "Great screen."

    Pattern: attribute (ADJ) --amod--> aspect noun in a sentence with no verb
    or auxiliary. Also covers coordinated noun fragments such as
    "Great screen and poor keyboard."
    """
    if attr.dep_ != "amod" or attr.pos_ != "ADJ":
        return False
    if attr.head != aspect:
        return False
    return not _sentence_has_verb(aspect)


# ---------------------------------------------------------------------------
# 5. Conjoined Attributes
# ---------------------------------------------------------------------------
def check_conjoined_attribute(aspect: Any, attr: Any) -> bool:
    """Check Conjoined Attributes, e.g. "The screen is bright and clear."

    Predicative case: attribute --conj--> first attribute (acomp/attr/oprd/
    advmod) whose head is a verb/AUX and whose subject is the aspect.
    Verbless case: attribute --conj--> first adjective modifying the aspect
    noun in a sentence without a verb, e.g. "A bright and clear screen."
    """
    if attr.dep_ != "conj" or attr.pos_ not in {"ADJ", "ADV"}:
        return False
    first_attr = attr.head
    if first_attr is None or first_attr == attr:
        return False
    if first_attr.pos_ not in {"ADJ", "ADV"}:
        return False

    # Predicative coordination: "screen is bright and clear".
    if first_attr.dep_ in {"acomp", "attr", "oprd", "advmod"}:
        verb = first_attr.head
        if verb is not None and verb.pos_ in {"VERB", "AUX"}:
            return subject_verb(aspect) == verb

    # Predicative ROOT adjective: "screen is dim and blurry" (spaCy attaches
    # the subject directly to the first adjective and treats "is" as auxpass).
    if first_attr.pos_ == "ADJ" and first_attr.head == first_attr:
        return subject_predicate(aspect) == first_attr

    # Verbless adjectival coordination: "a bright and clear screen".
    if (
        first_attr.dep_ == "amod"
        and attr.pos_ == "ADJ"
        and first_attr.head == aspect
        and not _sentence_has_verb(aspect)
    ):
        return True
    return False


# ---------------------------------------------------------------------------
# 6. Verb-Object Relation
# ---------------------------------------------------------------------------
def check_verb_dobj_advmod(aspect: Any, attr: Any) -> bool:
    """Check Verb-Object Relation, e.g. "The update drains the battery."

    Preferred form (paper Example 3): aspect --dobj--> verb <--advmod--
    attribute (ADV), as in "The new update drains the battery life too
    quickly" -> (battery life, quickly, ...). When no adverbial modifier is
    present, the verb itself serves as the attribute, as in "The update drains
    the battery."
    """
    verb_for_aspect = direct_object_verb(aspect)
    if verb_for_aspect is None:
        return False

    # Explicit adverbial manner/degree attribute.
    if attr.pos_ == "ADV" and _is_verb_advmod_of(attr, verb_for_aspect):
        return True

    # Verb-as-attribute fallback when no non-negation advmod modifies the verb
    # and the object is not already modified by an explicit adjective (which
    # the Verb-Adjective-Noun rule should capture instead).
    if attr.pos_ == "VERB" and attr.dep_ == "ROOT" and attr == verb_for_aspect:
        if attr.lemma_.lower() in NON_OPINION_VERBS:
            return False
        object_noun = aspect if aspect.dep_ in DIRECT_OBJECT_DEPS else aspect.head
        has_object_adjective = any(
            child.dep_ == "amod" and child.pos_ == "ADJ"
            for child in (object_noun.children if object_noun is not None else [])
        )
        if has_object_adjective:
            return False
        has_advmod = any(
            _is_verb_advmod_of(child, verb_for_aspect) for child in verb_for_aspect.children
        )
        if not has_advmod:
            return True
    return False


# ---------------------------------------------------------------------------
# Registry and orchestration
# ---------------------------------------------------------------------------
PATTERN_CHECKERS: List[Tuple[str, PatternChecker]] = [
    (PATTERN_NVA, check_nva_acomp),
    (PATTERN_VAN, check_van_amod),
    (PATTERN_NVA_ADV, check_nva_advmod),
    (PATTERN_VERBLESS, check_verbless_an_na),
    (PATTERN_CONJOINED, check_conjoined_attribute),
    (PATTERN_VERB_OBJECT, check_verb_dobj_advmod),
]

PATTERN_CHECKER_NAMES = {
    PATTERN_NVA: "check_nva_acomp",
    PATTERN_VAN: "check_van_amod",
    PATTERN_NVA_ADV: "check_nva_advmod",
    PATTERN_VERBLESS: "check_verbless_an_na",
    PATTERN_CONJOINED: "check_conjoined_attribute",
    PATTERN_VERB_OBJECT: "check_verb_dobj_advmod",
}

PATTERN_DEPENDENCIES = {
    PATTERN_NVA: "nsubj, acomp",
    PATTERN_VAN: "amod on attr/dobj/pobj noun",
    PATTERN_NVA_ADV: "nsubj, advmod",
    PATTERN_VERBLESS: "amod (no verb in sentence)",
    PATTERN_CONJOINED: "conj",
    PATTERN_VERB_OBJECT: "dobj, advmod",
}

PATTERN_EXAMPLES = {
    PATTERN_NVA: "The screen is bright.",
    PATTERN_VAN: "It has a beautiful keyboard.",
    PATTERN_NVA_ADV: "Software works flawlessly.",
    PATTERN_VERBLESS: "Great screen.",
    PATTERN_CONJOINED: "The screen is bright and clear.",
    PATTERN_VERB_OBJECT: "The update drains the battery.",
}


def match_pattern(aspect: Any, attr: Any) -> Optional[str]:
    """Return the first matching pattern name for an (aspect, attr) pair."""
    for pattern_name, checker in PATTERN_CHECKERS:
        if checker(aspect, attr):
            return pattern_name
    return None


def all_matching_patterns(aspect: Any, attr: Any) -> List[str]:
    """Return every pattern checker that accepts the pair (for diagnostics)."""
    return [name for name, checker in PATTERN_CHECKERS if checker(aspect, attr)]


def explain_pattern_match(pattern_name: str, aspect: Any, attr: Any) -> str:
    """Generate a human-readable explanation of the matched dependency rule."""
    a_text = f'"{attr.text}"' if hasattr(attr, "text") else f'"{attr}"'
    asp_text = f'"{aspect.text}"' if hasattr(aspect, "text") else f'"{aspect}"'

    if pattern_name == PATTERN_NVA:
        verb = attr.head
        if aspect.dep_ == "conj":
            return (
                f"{asp_text} is a conjunct of the subject {aspect.head.text!r}; together they "
                f"share the verb {verb.text!r}, and {a_text} is its adjectival complement "
                f"(nsubj + acomp)."
            )
        return (
            f"{asp_text} is the nominal subject (nsubj) of {verb.text!r}, and {a_text} is "
            f"its adjectival complement (acomp): {aspect.text} ←nsubj— {verb.text} —acomp→ {attr.text}."
        )
    if pattern_name == PATTERN_VAN:
        carrier = _van_carrier(aspect)
        carrier_text = carrier.text if carrier is not None else aspect.text
        relation = "is a conjunct of" if aspect.dep_ == "conj" and carrier is not None and carrier != aspect else f"is in a {aspect.dep_} position"
        return (
            f"{a_text} is an adjectival modifier (amod) of {carrier_text!r}; {asp_text} "
            f"{relation} that noun phrase. The adjective modifies the noun, not a predicate."
        )
    if pattern_name == PATTERN_NVA_ADV:
        verb = attr.head
        if aspect.dep_ == "conj":
            return (
                f"{asp_text} is a conjunct of the subject {aspect.head.text!r} of "
                f"{verb.text!r}; {a_text} is an adverbial modifier (advmod) of that verb."
            )
        return (
            f"{asp_text} is the nominal subject (nsubj) of {verb.text!r}, and {a_text} is "
            f"an adverbial modifier (advmod) describing how that verb is performed."
        )
    if pattern_name == PATTERN_VERBLESS:
        return (
            f"{a_text} is an adjectival modifier (amod) applied directly to {asp_text} "
            f"in a verbless noun phrase (no VERB/AUX token in the sentence)."
        )
    if pattern_name == PATTERN_CONJOINED:
        first_attr = attr.head
        if first_attr.head is not None and first_attr.head.pos_ in {"VERB", "AUX"}:
            verb = first_attr.head
            return (
                f"{a_text} is coordinated (conj) with {first_attr.text!r}, and both are "
                f"predicative attributes of {verb.text!r} whose subject is {asp_text}."
            )
        return (
            f"{a_text} is coordinated (conj) with {first_attr.text!r}; both adjectives "
            f"modify the verbless noun phrase {asp_text}."
        )
    if pattern_name == PATTERN_VERB_OBJECT:
        verb = direct_object_verb(aspect)
        verb_text = verb.text if verb is not None else "the verb"
        if attr.pos_ == "ADV":
            return (
                f"{verb_text!r} takes {asp_text} as its direct object (dobj), and {a_text} "
                f"is an adverbial modifier (advmod) describing that action. The attribute "
                f"is the manner/degree of the verb-object relation, not a static property."
            )
        return (
            f"{verb_text!r} takes {asp_text} as its direct object (dobj); with no adverbial "
            f"modifier present, the verb itself is the attribute of the relation."
        )
    return f"Pattern {pattern_name!r} matched for {asp_text} and {a_text}."


__all__ = [
    "PatternChecker",
    "PATTERN_CHECKERS",
    "PATTERN_CHECKER_NAMES",
    "PATTERN_DEPENDENCIES",
    "PATTERN_EXAMPLES",
    "PATTERN_NAMES",
    "check_nva_acomp",
    "check_van_amod",
    "check_nva_advmod",
    "check_verbless_an_na",
    "check_conjoined_attribute",
    "check_verb_dobj_advmod",
    "match_pattern",
    "all_matching_patterns",
    "explain_pattern_match",
]
