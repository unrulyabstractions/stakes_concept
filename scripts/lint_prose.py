"""Flag chatbot language in the paper's LaTeX prose.

    python scripts/lint_prose.py --paths ~/work/papers/stakes
    python scripts/lint_prose.py --paths sections/results.tex --json
    python scripts/lint_prose.py --doc          # the rule table, as Markdown

Each hit prints file:line, the rule id, its severity and the sentence. Severity "error" means always
fix. Severity "warn" means judge in context: the phrase has legitimate scientific uses. The rules
and their sources are in docs/CHATBOT_PATTERNS.md, which `--doc` keeps in step with RULES.

The linter reads prose only. It skips the preamble, comments, math, tables, TikZ, verbatim blocks,
alt text (\\Description), and the arguments of \\cite, \\ref, \\label and \\includegraphics. Captions
are prose and are read. A hit is a prompt to rewrite, not evidence that a model wrote the text.

Exit status is 1 when a hit at or above --fail-on is found (default: error), else 0.
"""

import argparse
import fnmatch
import json
import os
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_EXCLUDE = ('sections/abstract.tex', 'sections/introduction.tex', 'worktree/*', 'tmp/*')
LONG_SENTENCE_WORDS = 30
SOFT_PER_PARAGRAPH = 2  # soft-vocabulary hits in one paragraph before any is reported
NUMBERS_PER_SENTENCE = 2  # numeric literals in one body sentence before it is reported
RESTATE_OVERLAP = 0.5  # content-word Jaccard of a paragraph's first and last sentence

GROUPS = ('vocabulary', 'constructions', 'punctuation', 'metaphor', 'filler', 'restatement', 'scaffolding', 'chat')
GROUP_TITLES = {
    'vocabulary': 'Vocabulary',
    'constructions': 'Constructions',
    'punctuation': 'Punctuation',
    'metaphor': 'Metaphor and personification',
    'filler': 'Filler and hedges',
    'restatement': 'Restatement',
    'scaffolding': 'Scaffolding',
    'chat': 'Chat leakage',
}


@dataclass
class Rule:
    id: str
    group: str
    severity: str  # 'error' or 'warn'
    title: str
    pattern: str | None  # regex, case-insensitive unless `case` is True
    example: str
    rewrite: str
    scope: str = 'sentence'  # sentence | prose (not list items) | paragraph | first | heading | label | soft | special
    case: bool = False
    allow: str | None = None  # a hit whose sentence matches this regex is dropped
    body_only: bool = False  # skip sentences inside captions
    source: str = ''
    regex: re.Pattern | None = field(default=None, repr=False)
    allow_re: re.Pattern | None = field(default=None, repr=False)

    def __post_init__(self):
        flags = 0 if self.case else re.IGNORECASE
        if self.pattern:
            self.regex = re.compile(self.pattern, flags)
        if self.allow:
            self.allow_re = re.compile(self.allow, flags)


R = Rule
RULES = [
    # Vocabulary: words with a large measured excess in LLM-era abstracts (Kobak et al.; Juzek and
    # Ward; Liang et al.) or on the Wikipedia field guide.
    R(
        'V01',
        'vocabulary',
        'error',
        'delve',
        r'\bdelv(e|es|ed|ing)\b',
        'We delve into the mechanism.',
        'We examine the mechanism.',
        source='Kobak; Juzek-Ward; Wikipedia',
    ),
    R(
        'V02',
        'vocabulary',
        'error',
        'underscore as a verb',
        r'\bunderscor(e|es|ed|ing)\b',
        'This underscores the need for care.',
        'This shows that care is needed.',
        source='Kobak; Juzek-Ward',
    ),
    R(
        'V03',
        'vocabulary',
        'error',
        'showcase',
        r'\bshowcas(e|es|ed|ing)\b',
        'showcasing strong performance',
        'with strong performance',
        source='Kobak; Juzek-Ward; Liang',
    ),
    R(
        'V04',
        'vocabulary',
        'error',
        'tapestry, realm',
        r'\btapestr(y|ies)\b|\brealms?\b',
        'in the realm of interpretability',
        'in interpretability',
        source='Wikipedia; Liang; Juzek-Ward',
    ),
    R(
        'V05',
        'vocabulary',
        'error',
        'intricate, intricacies',
        r'\bintrica(te|cies|cy)\b',
        'the intricate interplay of layers',
        'how the layers interact',
        source='Liang (reviews); Juzek-Ward',
    ),
    R(
        'V06',
        'vocabulary',
        'error',
        'meticulous',
        r'\bmeticulous(ly)?\b',
        'a meticulously curated dataset',
        'a dataset we checked by hand',
        source='Liang (reviews); Kobak',
    ),
    R(
        'V07',
        'vocabulary',
        'error',
        'pivotal',
        r'\bpivotal\b',
        'plays a pivotal role',
        'drives the effect',
        source='Liang; Kobak',
    ),
    R(
        'V08',
        'vocabulary',
        'error',
        'garner, boast, groundbreaking',
        r'\bgarner(s|ed|ing)?\b|\bboast(s|ed|ing)?\b|\bground-?breaking\b',
        'The dataset boasts a million rows.',
        'The dataset has a million rows.',
        source='Juzek-Ward',
    ),
    R(
        'V09',
        'vocabulary',
        'error',
        'foster, cultivate',
        r'\bfoster(s|ed|ing)?\b|\bcultivat(e|es|ed|ing)\b',
        'fostering trust in the score',
        'so that users can trust the score',
        source='Wikipedia',
    ),
    R(
        'V10',
        'vocabulary',
        'error',
        'multifaceted, nuanced',
        r'\bmultifaceted\b|\bnuanced\b',
        'a multifaceted problem',
        'a problem with three parts',
        source='Kobak; Wikipedia',
    ),
    R(
        'V11',
        'vocabulary',
        'error',
        'promotional adjectives',
        r'\b(vibrant|profound(ly)?|renowned|nestled|in the heart of|diverse array|commitment to|seamless(ly)?|'
        r'holistic|unprecedented|remarkabl[ey]|versatile|innovative(ly)?|commendable|laudable|admirable|'
        r'noteworthy|ingenious|invaluable|game-?chang(er|ing)|cutting-edge)\b',
        'a remarkably versatile probe',
        'a probe that works on four sets',
        source='Wikipedia; Liang appendix',
    ),
    R(
        'V12',
        'vocabulary',
        'error',
        'abstract landscape',
        r'\b(evolving|research|broader|current|rapidly \w+|AI|safety|policy) landscape\b',
        'the evolving landscape of AI safety',
        'recent AI safety work',
        allow=r'\bloss landscape\b',
        source='Wikipedia',
    ),
    R(
        'V13',
        'vocabulary',
        'error',
        'resonate, quietly',
        r'\bresonat(e|es|ed|ing)\b|\bquietly\b',
        'The fix quietly changes the score.',
        'The fix changes the score.',
        source='Wikipedia; Graphite via Inc.',
    ),
    R(
        'V14',
        'vocabulary',
        'error',
        'hype adverbs',
        r'\b(undoubtedly|undeniably|impressively|compellingly|aptly|innovatively)\b',
        'The probe undoubtedly works.',
        'The probe works on all four sets.',
        source='Liang appendix',
    ),
    R(
        'V15',
        'vocabulary',
        'error',
        'inflated collocations',
        r'\bcrucial (role|importance)\b|\b(valuable|key|deeper|novel) insights?\b|'
        r'\bcomprehensive (overview|understanding|analysis|evaluation|study)\b|'
        r'\bsignificant (advancements?|impact|role|strides)\b',
        'This provides valuable insights.',
        'This shows that the order forms in pretraining.',
        source='Kobak common set',
    ),
    R(
        'V16',
        'vocabulary',
        'warn',
        'sentence-initial Additionally',
        r'(^|[.!?]\s+)Additionally,',
        'Additionally, we fit a second probe.',
        'We also fit a second probe.',
        case=True,
        source='Kobak; Wikipedia',
    ),
    R(
        'V17',
        'vocabulary',
        'warn',
        'soft vocabulary in density',
        r'\b(interplay|crucial(ly)?|notably|comprehensive|enhanc(e|es|ed|ing)|leverag(e|es|ed|ing)|'
        r'advancements?|elucidat\w*|delineat\w*|accentuat\w*|adept|surpass(es|ed|ing)?|'
        r'deliberate(ly)?|emphasiz(e|es|ed|ing)|aligns? (well )?with|effectively|intriguing(ly)?|'
        r'robust(ly)? (framework|approach|method|solution|performance))\b',
        'Notably, we leverage a comprehensive set that enhances the probe.',
        'We use a set of 372 tasks. The probe gains accuracy.',
        scope='soft',
        source='Kobak common set; Liang appendix; Wikipedia',
    ),
    # Constructions.
    R(
        'C01',
        'constructions',
        'error',
        'significance inflation',
        r'\bstands as\b|\bserves as an? (testament|reminder)\b|\bis an? (testament|reminder)\b|'
        r'\bplays? an? (crucial|pivotal|vital|key|central|critical|important|significant) role\b|'
        r'\b(crucial|pivotal|vital) moment\b|\bsetting the stage\b|\bmarks? an? (shift|turning point)\b|'
        r'\breflects? (a )?broader\b|\bindelible\b|\bdeeply rooted\b|\bfocal point\b|\bpav(e|es|ed|ing) the way\b|'
        r"\bin today's\b|\ba testament to\b",
        'Stakes play a key role in safety.',
        'Stakes change how the model answers.',
        source='Wikipedia',
    ),
    R(
        'C02',
        'constructions',
        'error',
        'superficial -ing tail',
        r',\s+(highlighting|underscoring|showcasing|symbolizing|fostering|cementing|paving the way)\b',
        'The probe transfers, highlighting its generality.',
        'The probe transfers to all four sets.',
        source='Wikipedia; Reinhart et al.',
    ),
    R(
        'C03',
        'constructions',
        'warn',
        'soft -ing tail',
        r',\s+(emphasizing|reflecting|ensuring|contributing to|enhancing)\b',
        'The score rises, reflecting the label.',
        'The score rises with the label.',
        source='Wikipedia',
    ),
    R(
        'C04',
        'constructions',
        'warn',
        'copula avoidance',
        r'\b(serves|functions|stands|operates|acts) as (a|an|the)\b',
        'The shuffle serves as a control.',
        'The shuffle is a control.',
        source='Wikipedia',
    ),
    R(
        'C05',
        'constructions',
        'error',
        '"X, not Y" punch line',
        r',\s+not\s+(a |an |the )?[\w-]+( [\w-]+){0,2}[.!]$',
        'It is a topology, not a genre.',
        'It is a topology.',
        allow=r'not (significant|shown|reported|used|included|available|zero|negative|positive)\b',
        source='Wikipedia; Arize; GitHub claude-code #77136',
    ),
    R(
        'C06',
        'constructions',
        'error',
        '"It is not X. It is Y."',
        r"\b(it|this|that)( is|'s) not\b[^.]{1,60}[.;,]\s*(it|this|that)( is|'s)\b|\bisn'?t just\b",
        'It is not a bug. It is the design.',
        'The design causes it.',
        scope='paragraph',
        source='Wikipedia; Graphite',
    ),
    R(
        'C07',
        'constructions',
        'warn',
        'not only / not just',
        r'\bnot (just|only|merely|simply)\b[^.]{0,80}\bbut( also)?\b',
        'The score is not only fast but also cheap.',
        'The score is fast and cheap.',
        source='Wikipedia',
    ),
    R(
        'C08',
        'constructions',
        'error',
        'rather than merely',
        r'\brather than (merely|simply|just)\b|\bshould be (treated|read|seen|understood) as\b[^.]{0,60}\brather than\b',
        'We test it rather than merely assume it.',
        'We test it.',
        source='Graphite; Wikipedia',
    ),
    R(
        'C09',
        'constructions',
        'warn',
        'rule of three with abstract nouns',
        r'\b\w+(tion|ity|ness|ment|ence|ency|ance|ancy|ism)s?, \w+(tion|ity|ness|ment|ence|ency|ance|ancy|ism)s?,? and '
        r'\w+(tion|ity|ness|ment|ence|ency|ance|ancy|ism)s?\b',
        'It brings clarity, transparency, and accountability.',
        'Auditors can read the score.',
        source='Wikipedia; Arize',
    ),
    R(
        'C10',
        'constructions',
        'error',
        'vague attribution',
        r'\b(experts|observers|critics|researchers|scholars|commentators|many) (argue|note|believe|suggest|have (noted|argued|cited|suggested))\b|'
        r'\bseveral (sources|studies|works)\b|\bstudies (show|have shown)\b',
        'Researchers argue that probes are fragile.',
        'Probes fail under paraphrase, with the citation.',
        allow=r'\bCITE\b',
        source='Wikipedia',
    ),
    R(
        'C11',
        'constructions',
        'warn',
        'challenges-and-outlook formula',
        r'\bdespite (these|its|the|such) (challenges|limitations|caveats)\b|\bfuture (outlook|directions)\b|'
        r'\bremains to be seen\b|\bexciting (avenues?|directions?|opportunit\w+)\b',
        'Despite these challenges, the score holds promise.',
        'The score fails on long prompts.',
        source='Wikipedia',
    ),
    R(
        'C12',
        'constructions',
        'error',
        '"it is worth noting"',
        r"\bit('s| is) (important|worth|crucial|essential|key|interesting) (to (note|mention|emphasi[sz]e|stress|remember|highlight|point out)|noting|mentioning|stating)\b|"
        r'\bworth (noting|naming|knowing|stating plainly|mentioning|emphasi[sz]ing)\b',
        'It is worth noting that the probe is linear.',
        'The probe is linear.',
        source='Wikipedia; Graphite',
    ),
    R(
        'C13',
        'constructions',
        'error',
        'prompt-referring hedges',
        r'\bbased on (the )?(available|provided) (information|sources|text|context|data)\b|\bbased on the provided\b|'
        r'\baccording to the (provided )?(text|context|passage|document)\b|\bnot widely (documented|available)\b|'
        r'\bspecific details are limited\b',
        'Based on the provided text, the score is linear.',
        'The score is linear.',
        source='Sun et al.; Wikipedia',
    ),
    R(
        'C14',
        'constructions',
        'warn',
        'hedge stack',
        r'\b(may|might|could|possibly|potentially|perhaps|arguably|somewhat|seems?|appears?)\s+(\w+\s+)?'
        r'(possibly|potentially|perhaps|arguably|somewhat|suggests?|indicates?|(seem|appear)s? to)\b',
        'This may potentially suggest a trend.',
        'This suggests a trend.',
        source='Graphite; GitHub #77136',
    ),
    R(
        'C15',
        'constructions',
        'error',
        'cleft',
        r"^What (\w+ ){1,6}(is|was|does|did|matters)\b|\bThe (thing|reason|point|question|one thing|part) (that |which )?[^.]{0,40}\bis (that|whether|how|why)\b|"
        r'\bis what (makes|drives|matters|separates|lets|gives|counts)\b',
        'What the test does is compare two probes.',
        'The test compares two probes.',
        case=True,
        allow=r'\?$',
        source='user style',
    ),
    R(
        'C16',
        'constructions',
        'warn',
        'it-cleft',
        r'\b[Ii]t (is|was) (only )?(the|this|these|those|our|their|its|precisely|exactly) [^,.;]{1,50}? (that|which|who) ',
        'It is the variance that drives the gap.',
        'The variance drives the gap.',
        case=True,
        source='user style',
    ),
    R(
        'C17',
        'constructions',
        'error',
        'ornate connective',
        r'\b(thereby|wherein|whereby|moreover|furthermore|hence|thence|therein|henceforth|notwithstanding|heretofore)\b',
        'The probe is linear; hence it is cheap.',
        'The probe is linear, so it is cheap.',
        source='user style',
    ),
    R(
        'C18',
        'constructions',
        'error',
        'aphorism',
        r'\b(stands|works|holds) alone\b|\bis only as \w+ as\b|\bless is more\b|\bthe map is not the\b|'
        r'\bless like an? \w+ and more like\b',
        'Neither half stands alone.',
        'A complete audit reports both halves.',
        source='user style; Graphite',
    ),
    R(
        'C19',
        'constructions',
        'error',
        'punchy fragment',
        None,
        'Not a detail. A design decision.',
        'The choice of layer changes the result.',
        scope='special',
        source='explainx; user style',
    ),
    R(
        'C20',
        'constructions',
        'warn',
        'long sentence',
        None,
        'A sentence of more than thirty words.',
        'Two short sentences.',
        scope='special',
        source='user style',
    ),
    R(
        'C21',
        'constructions',
        'warn',
        'hypothetical setup opener',
        r"^(One (might|could|may|would)|(A|An|The|Some|Any|Such an?) [\w-]+( [\w-]+){0,3} (could|might|would)|"
        r"Suppose|Imagine|Picture|Consider an? |If (we|one|a|an) [^,]{0,60}, (it|they|one|we) (could|might|would))\b",
        'A probe could in principle read stakes.',
        'We fit a probe that reads stakes.',
        scope='first',
        source='task brief',
    ),
    R(
        'C22',
        'constructions',
        'warn',
        'colon reveal',
        r"^[A-Z][\w'-]*( [\w'-]+){0,3}: [a-zA-Z]|;\s+in practice,",
        'The catch: the probe is linear.',
        'The probe is linear.',
        body_only=True,
        scope='prose',
        source='HN; explainx',
    ),
    R(
        'C23',
        'constructions',
        'warn',
        'nominalization density',
        None,
        'The utilization of the implementation enables the facilitation of evaluation.',
        'We use the code to evaluate.',
        scope='special',
        source='Reinhart et al.',
    ),
    # Punctuation.
    R(
        'P01',
        'punctuation',
        'error',
        'em dash',
        r'\u2014|(?<!-)---(?!-)|(?<=[A-Za-z)]) -- (?=[A-Za-z(])',
        'The fix is simple --- rerun it.',
        'The fix is simple. Rerun it.',
        case=True,
        source='Wikipedia; Czuma; Arize; user style',
    ),
    R(
        'P02',
        'punctuation',
        'error',
        'curly quotes, emoji, tracking links',
        '[\u201c\u201d\u2018\u2019\U0001f300-\U0001faff\u2600-\u27bf]|utm_source=',
        '\u201cstakes\u201d',
        '``stakes\'\'',
        case=True,
        source='Wikipedia',
    ),
    R(
        'P03',
        'punctuation',
        'error',
        'exclamation mark',
        r'(?<=\w)!',
        'The probe works!',
        'The probe works.',
        source='chat register',
    ),
    R(
        'P04',
        'punctuation',
        'warn',
        'semicolon chain',
        r';[^;]*;',
        'It is linear; it is cheap; it transfers.',
        'It is linear and cheap. It transfers.',
        source='GitHub #77136',
    ),
    R(
        'P05',
        'punctuation',
        'warn',
        'rhetorical question',
        r'\?$',
        'Why does this matter?',
        'State the answer.',
        body_only=True,
        source='Graphite',
    ),
    # Metaphor and personification.
    R(
        'M01',
        'metaphor',
        'error',
        'Claude stock metaphors',
        r'\bload[- ]bearing\b|\b(carr(y|ies|ied)|does|do) the (argument|weight|load|heavy lifting)\b|\bearns? its (keep|place)\b|'
        r'\ba dial worth\b|\bthe unlock\b|\bsmoking gun\b|\bbelt[- ]and[- ]suspenders\b|\bmoves? the needle\b|'
        r"\btells the (whole )?story\b|\bwearing an? [\w']+ clothing\b|\bdressed (up )?as\b|\bthe (trap|catch|kicker) is\b",
        'These numbers carry the argument.',
        'These numbers support the claim.',
        source='Anthropic prompting guide; HN; developersdigest',
    ),
    R(
        'M02',
        'metaphor',
        'warn',
        'stock academic metaphors',
        r'\bsheds? (new )?light on\b|\bthrough the lens of\b|\ba window into\b|\bpaints? an? (\w+ )?picture\b|'
        r'\bdeep dive\b|\bdouble-edged sword\b|\bnorth star\b|\bsilver bullet\b|\btip of the iceberg\b|'
        r'\blow-hanging fruit\b|\bnavigat(e|es|ing) the\b|\bat the end of the day\b|\bunlock(s|ed|ing)?\b',
        'This sheds light on the probe.',
        'This shows what the probe reads.',
        source='Wikipedia',
    ),
    R(
        'M03',
        'metaphor',
        'error',
        'personified abstraction',
        r'\b(the|this|that|each|every|our|its) (data|datum|result|metric|statistic|score|probe|number|evidence|test|'
        r'analysis|figure|table|estimate|curve|direction|signal|gap|effect|readout|label|method)s? '
        r'(wants?|refuses?|insists?|tells? us|knows?|believes?|hides?|cares?|tries to|decides?|prefers?|demands?|'
        r'hopes?|fears?|remembers?|forgets?|chooses?|sees?|notices?|likes?|hates?)\b',
        'The statistic wants a large sample.',
        'The statistic needs a large sample.',
        source='user style; Anthropic',
    ),
    R(
        'M04',
        'metaphor',
        'warn',
        'verbs used as metaphor',
        r'\b(result|score|gap|effect|claim|point|argument|finding|value|number|estimate|signal|difference|metric)s? '
        r'(lands?|landed|settles?|settled|surfaces?|surfaced|sits?|sat)\b',
        'The gap surfaces in long prompts.',
        'The gap appears in long prompts.',
        source='Anthropic; GitHub #77136',
    ),
    # Filler and hedges.
    R(
        'F01',
        'filler',
        'error',
        'the honest family',
        r'\bhonest(ly)?\b|\bfrankly\b|\btruly\b|\bgenuinely\b|\bthe real (question|point|issue|story)\b|'
        r'\bto be (clear|fair|honest)\b|\bstated fairly\b',
        'The honest answer is that it fails.',
        'It fails.',
        source='Arize; Graphite; HN',
    ),
    R('F02', 'filler', 'warn', 'genuine', r'\bgenuine\b', 'a genuine improvement', 'an improvement', source='Graphite'),
    R(
        'F03',
        'filler',
        'error',
        'salience flag',
        r'(^|[.;:]\s+)(this|that|it) matters\b|, which matters\b|\bmatters (because|more than|here|most)\b|'
        r'\bThe one thing\b|\bwhat matters\b',
        'This matters because probes are cheap.',
        'Probes are cheap.',
        source='Arize; Graphite',
    ),
    R(
        'F04',
        'filler',
        'error',
        'emphatic intensifier',
        r'\b(every single|single most|absolutely|incredibly|literally|basically)\b|,\s*(full stop|period)\s*[.]',
        'This is wrong, full stop.',
        'This is wrong.',
        source='Graphite; HN',
    ),
    R(
        'F05',
        'filler',
        'warn',
        'soft intensifier',
        r'\b(really|obviously|actually|essentially|simply put|put simply|in short|of course)\b',
        'The probe is really linear.',
        'The probe is linear.',
        source='Graphite',
    ),
    R(
        'F06',
        'filler',
        'error',
        'signpost and teaser',
        r"\bHere'?s (the|what|why|how|where)\b|\bHere is (the|what|why|how|a)\b|"
        r'\bThe (key|short|real|main) (point|answer|part|thing|takeaway|insight) is\b|\b(the|key) takeaway\b|'
        r"\bbottom line\b|\bLet'?s (look|dig|break|unpack|explore|turn|see)\b",
        "Here's the part that surprises people.",
        'The probe also reads tense.',
        allow=r'\bHere,? we\b',
        source='Anthropic; Arize; Wikipedia',
    ),
    R(
        'F07',
        'filler',
        'warn',
        'without losing',
        r'\bwithout (losing|sacrificing|compromising)\b',
        'It is fast without sacrificing accuracy.',
        'It is fast and accurate.',
        source='Graphite',
    ),
    R(
        'F08',
        'filler',
        'error',
        '"No X. No Y."',
        r'\bNo \w+[.,] No \w+',
        'No labels. No tuning.',
        'It needs neither labels nor tuning.',
        case=True,
        scope='paragraph',
        source='HN; Wikipedia',
    ),
    # Restatement.
    R(
        'R01',
        'restatement',
        'warn',
        'restating connective',
        r'\b(in other words|that is to say|put differently|to put it another way|said differently|stated differently)\b',
        'In other words, the probe is linear.',
        'Delete the restated sentence.',
        source='Anthropic prompting guide',
    ),
    R(
        'R02',
        'restatement',
        'warn',
        'summary opener',
        r'^(In (summary|conclusion|short|sum)|Overall|To summari[sz]e|Taken together|All in all|The upshot)\b',
        'Overall, the probe works.',
        'Delete it, or keep one in the conclusion.',
        source='Wikipedia; Anthropic',
    ),
    R(
        'R03',
        'restatement',
        'warn',
        'paragraph ends by restating its opener',
        None,
        'A paragraph whose last sentence repeats its first.',
        'Delete the last sentence.',
        scope='special',
        source='Anthropic prompting guide',
    ),
    # Scaffolding.
    R(
        'S01',
        'scaffolding',
        'error',
        'Title Case heading',
        None,
        'Results On Cross Model Transfer',
        'Results on cross-model transfer',
        scope='heading',
        source='user style',
    ),
    R(
        'S02',
        'scaffolding',
        'error',
        'scaffolding label',
        r'^(Setup|Decision \d+|Step \d+|Note|Key (idea|point|insight|takeaway)s?|TL;?DR|Takeaways?|Bottom line|'
        r'Verdict|Honest caveat|Why (it|this) matters|What (changed|holds up|was wrong|we found)|Revised|Retracted)[.:]?$',
        'Setup:',
        'What to compare.',
        scope='label',
        source='user style; explainx',
    ),
    R(
        'S03',
        'scaffolding',
        'error',
        'inline scaffolding label',
        r'^(Setup|Takeaway|Caveat|Key point|Note|Revised|Retracted|What (changed|holds up|was wrong)|Bottom line|Verdict):',
        'Takeaway: the probe is linear.',
        'The probe is linear.',
        source='explainx',
    ),
    R(
        'S04',
        'scaffolding',
        'warn',
        'more than one bold term in a paragraph',
        None,
        'A paragraph with three \\textbf terms.',
        'Bold one term, at its definition.',
        scope='special',
        source='Wikipedia; user style',
    ),
    R(
        'S05',
        'scaffolding',
        'error',
        'file path or provenance in prose',
        r'\b[\w/-]+\.(py|ipynb|sh|csv|json|yaml|jsonl|parquet)\b|\bgenerated by\b|\bscripts?/',
        'Generated by scripts/fit.py.',
        'Delete it.',
        source='user style',
    ),
    R(
        'S06',
        'scaffolding',
        'warn',
        'process history',
        r'\bwe (initially|originally|first) (tried|attempted)\b|\b(an|our|the) (earlier|previous|prior|initial|first) (attempt|draft|version|prototype)\b|'
        r'\b(crash(ed|es)?|out of memory|timed out)\b|\bwe re-?ran\b',
        'We first tried a deeper probe, which crashed.',
        'Delete it.',
        source='user style',
    ),
    R(
        'S07',
        'scaffolding',
        'warn',
        'justification of standard practice',
        r'\b(as is )?(standard|common|customary|conventional) practice\b|\bfor (simplicity|convenience)\b|'
        r'\bwe (chose|choose|opt|opted) to\b|\bthis (choice|decision) (is|was) (reasonable|motivated|justified|natural|deliberate)\b|'
        r'\bit is (natural|reasonable|standard) to\b|\bwe deliberately\b|^Naturally,',
        'Following standard practice, we use five folds.',
        'We use five folds.',
        source='user style',
    ),
    R(
        'S08',
        'scaffolding',
        'warn',
        'numbers in body prose',
        None,
        'The probe reaches 0.91 on one set and 0.84 on another.',
        'Point at the table.',
        scope='special',
        source='user style',
    ),
    R(
        'S09',
        'scaffolding',
        'warn',
        'bold inline-header list item',
        r'\\item\s*(\[[^\]]*\]\s*)?\\textbf\{[^{}]*:\}',
        '\\item \\textbf{Speed:} the probe is fast.',
        '\\item The probe is fast.',
        scope='raw',
        source='Wikipedia; Arize',
    ),
    # Chat leakage.
    R(
        'D01',
        'chat',
        'error',
        'chat phrases',
        r"\bI hope this helps\b|\bCertainly!|\bOf course!|\bAbsolutely!|\bYou'?re (absolutely|completely) right\b|"
        r"\bWould you like\b|\bWant me to\b|\bShall I\b|\blet me know\b|\bIs there anything else\b|\bhappy to help\b|"
        r"\b(Great|Good|Excellent) (question|point|catch)\b|\bmore detailed breakdown\b|\bI hear you\b|"
        r"\bthat'?s (completely |totally )?(valid|understandable)\b|\byou'?ve got this\b",
        'Let me know if you want more.',
        'Delete it.',
        source='Wikipedia; Anthropic system prompt',
    ),
    R(
        'D02',
        'chat',
        'error',
        'AI self-reference',
        r'\bas an AI\b|\bas a (large )?language model\b|\bas of my (last )?(knowledge|training) (update|cutoff)\b|'
        r'\bmy knowledge cutoff\b',
        'As an AI, I cannot verify this.',
        'Delete it.',
        source='Wikipedia',
    ),
    R(
        'D03',
        'chat',
        'error',
        'placeholder',
        r'\[(Describe|Insert|Add|Your)[^\]]*\]|XX-XX|INSERT_\w+|example\.com|lorem ipsum|\bTODO\b|\bTBD\b|\bFIXME\b',
        '[Insert citation]',
        'The citation.',
        case=True,
        source='Wikipedia',
    ),
    R(
        'D04',
        'chat',
        'error',
        'narration of own actions',
        r"\bI'?ll now\b|\bNow I'?ll\b|\bLet me\b|\bI'?m going to\b|\bNext, I\b",
        'Let me now check the layer.',
        'We vary the layer.',
        source='Anthropic prompting guide',
    ),
    R(
        'D05',
        'chat',
        'error',
        'Markdown in LaTeX',
        r'\*\*[^*]+\*\*|(^|\s)#{1,3} \w',
        '**stakes**',
        '\\textbf{stakes}',
        case=True,
        source='Wikipedia',
    ),
]
RULES_BY_ID = {r.id: r for r in RULES}

# Masking: environments whose body is not prose, commands whose arguments are not prose.
MASK_ENVS = {
    'equation',
    'equation*',
    'align',
    'align*',
    'alignat',
    'alignat*',
    'aligned',
    'gather',
    'gather*',
    'multline',
    'multline*',
    'eqnarray',
    'eqnarray*',
    'displaymath',
    'math',
    'split',
    'cases',
    'tabular',
    'tabular*',
    'tabularx',
    'tabulary',
    'longtable',
    'array',
    'tikzpicture',
    'tikzcd',
    'pgfpicture',
    'verbatim',
    'Verbatim',
    'lstlisting',
    'minted',
    'comment',
    'algorithmic',
    'filecontents',
    'thebibliography',
    'tcolorbox',
    'promptcard',
}
DROP_CMDS = {  # the command and all its argument groups are not prose
    'label',
    'input',
    'include',
    'includegraphics',
    'url',
    'Description',
    'usepackage',
    'documentclass',
    'bibliography',
    'bibliographystyle',
    'vspace',
    'hspace',
    'addvspace',
    'setlength',
    'setcounter',
    'newcommand',
    'renewcommand',
    'providecommand',
    'DeclareRobustCommand',
    'def',
    'newenvironment',
    'renewenvironment',
    'begin',
    'end',
    'appindexsec',
    'appindexsub',
    'bycolumns',
    'hypersetup',
    'definecolor',
    'graphicspath',
    'newlength',
    'addtolength',
    'resizebox',
    'scalebox',
    'raisebox',
    'makebox',
    'parbox',
    'rule',
    'color',
    'pagestyle',
    'thispagestyle',
    'bibitem',
    'nocite',
    'phantom',
}
FIRST_ARG_DROP = {'href', 'textcolor', 'colorbox', 'hyperref'}
CITE_CMDS = {
    'cite',
    'citep',
    'citet',
    'citealp',
    'citealt',
    'citeauthor',
    'citeyear',
    'citeyearpar',
    'parencite',
    'textcite',
    'autocite',
}
REF_CMDS = {'ref', 'eqref', 'autoref', 'cref', 'Cref', 'pageref', 'nameref', 'vref'}
HEAD_CMDS = {'section', 'subsection', 'subsubsection', 'paragraph', 'subparagraph', 'chapter', 'part'}
LABEL_CMDS = {'leadin', 'paragraph', 'subparagraph'}
DASH_CMDS = {'textemdash', 'emdash'}

ABBREV = {
    'e.g',
    'i.e',
    'al',
    'fig',
    'figs',
    'eq',
    'eqs',
    'sec',
    'secs',
    'tab',
    'app',
    'vs',
    'cf',
    'etc',
    'approx',
    'resp',
    'no',
    'dr',
    'mr',
    'ms',
    'st',
    'ch',
    'pp',
    'vol',
    'viz',
}
STOP = set(
    'a an the and or of to in on at by for with from as is are was were be been it its this that these '
    'those we our they their which who what when where how why not no but so than then into over under '
    'per via each one two three'.split()
)
VERBISH = set(
    'is are was were be been being am has have had do does did can could will would may might must '
    'shall should holds hold fails fail follows follow works work rises rise falls fall drops drop grows '
    'grow fits fit changes change differs differ matches match helps help matters matter shows show '
    'stays stay remains remain gives give makes make takes take reads read sees see moves move '
    'agrees agree breaks break wins win loses lose goes go comes come runs run '
    'we it they he she i you there'.split()
)
TITLE_SMALL = set('a an the and or but nor of to in on at by for with from as vs via into over per up out off'.split())
NOMINAL = re.compile(r'^[a-z]{4,}(tion|tions|ment|ments|ness|ity|ities|ance|ence)$')
NUMBER = re.compile(r'(?<![\w.-])\d+(?:\.\d+)?(?:--\d+(?:\.\d+)?)?%?(?![\w])|\bNUM\b')
WORD = re.compile(r"[A-Za-z0-9][\w'-]*")


@dataclass
class Sentence:
    text: str
    offs: list  # original offset of each character in text
    para: int
    index: int  # position in its paragraph
    caption: bool
    item: bool = False  # the paragraph is one list item


@dataclass
class Hit:
    file: str
    line: int
    rule: str
    severity: str
    match: str
    sentence: str

    def as_dict(self):
        return {
            'file': self.file,
            'line': self.line,
            'rule': self.rule,
            'severity': self.severity,
            'title': RULES_BY_ID[self.rule].title,
            'match': self.match,
            'sentence': self.sentence,
        }


# ----------------------------------------------------------------------------------------------
# LaTeX to prose, keeping each character's original offset.


def _match_brace(s, i):
    """Index of the brace closing the one at s[i], or len(s) when unbalanced."""
    depth = 0
    j = i
    while j < len(s):
        c = s[j]
        if c == '\\':
            j += 2
            continue
        if c == '{':
            depth += 1
        elif c == '}':
            depth -= 1
            if depth == 0:
                return j
        j += 1
    return len(s)


def _arg_groups(s, i, limit=9):
    """Spans of the [..] and {..} groups that follow position i, with no blank line between."""
    spans = []
    j = i
    while len(spans) < limit:
        k = j
        while k < len(s) and s[k] in ' \t':
            k += 1
        if k < len(s) and s[k] == '*':
            k += 1
        if k >= len(s) or s[k] not in '[{':
            break
        if s[k] == '{':
            end = _match_brace(s, k)
        else:
            end = s.find(']', k)
            if end < 0:
                break
        spans.append((k, end))
        j = end + 1
    return spans


class Prose:
    """A file's prose: blanked LaTeX, its paragraphs and sentences, headings and bold counts."""

    def __init__(self, raw):
        self.raw = raw
        self.buf = list(raw)
        self.headings = []  # (kind, text, offset)
        self.captions = []  # (start, end) offsets of caption bodies
        self.bold = []  # offsets of \textbf outside captions
        self.marks = {}  # offset -> '¶' (paragraph) or '§' (list item)
        self._item_breaks = set()
        self._display_ends = []
        pos, self._par_newlines = 0, set()
        for line in raw.splitlines(keepends=True):
            if not line.strip() and line.endswith('\n'):
                self._par_newlines.add(pos + len(line) - 1)
            pos += len(line)
        self._mask()
        self._mark_display_ends()
        self.paragraphs = self._paragraphs()
        self.sentences = [s for p in self.paragraphs for s in p]

    # --- masking
    def _blank(self, a, b):
        for k in range(max(a, 0), min(b, len(self.buf))):
            self.buf[k] = ' '

    def _text(self):
        return ''.join(self.buf)

    def _mask(self):
        raw = self.raw
        # comments: a line that is only a comment does not end a TeX paragraph
        pos = 0
        for line in raw.splitlines(keepends=True):
            m = re.search(r'(?<!\\)%', line)
            if m:
                end = len(line.rstrip('\n'))
                whole = not line[: m.start()].strip()
                self._blank(pos + m.start(), pos + (len(line) if whole else end))
            pos += len(line)
        self.nocomment = s = self._text()
        doc = s.find('\\begin{document}')
        if doc >= 0:
            self._blank(0, doc + len('\\begin{document}'))
        # non-prose environments
        s = self._text()
        for m in re.finditer(r'\\begin\{([A-Za-z*]+)\}', s):
            env = m.group(1)
            if env not in MASK_ENVS or self.buf[m.start()] == ' ':
                continue
            end_tag = '\\end{%s}' % env
            depth, j = 1, m.end()
            while depth:
                nb = s.find('\\begin{%s}' % env, j)
                ne = s.find(end_tag, j)
                if ne < 0:
                    ne = len(s) - len(end_tag)
                    break
                if 0 <= nb < ne:
                    depth += 1
                    j = nb + 1
                else:
                    depth -= 1
                    j = ne + 1
            self._blank(m.start(), ne + len(end_tag))
            self._display_ends.append(ne + len(end_tag))
        # display and inline math; inline math becomes one token
        s = self._text()
        for pat in (r'\$\$.*?\$\$', r'\\\[.*?\\\]'):
            for m in re.finditer(pat, s, re.S):
                self._blank(m.start(), m.end())
                self._display_ends.append(m.end())
        s = self._text()
        for m in re.finditer(r'(?<!\\)\$(?:\\.|[^$\\])+?(?<!\\)\$|\\\((?:.|\n)*?\\\)', s):
            tok = 'NUM' if re.search(r'\d', m.group(0)) else 'MTH'
            self._blank(m.start(), m.end())
            for k, c in enumerate(tok):
                if m.start() + k < m.end():
                    self.buf[m.start() + k] = c
        # commands
        s = self._text()
        for m in re.finditer(r'\\([A-Za-z@]+)\*?', s):
            if self.buf[m.start()] != '\\':
                continue
            name, a, b = m.group(1), m.start(), m.end()
            groups = _arg_groups(s, b)
            if name in CITE_CMDS or name in REF_CMDS:
                tok = 'CITE' if name in CITE_CMDS else 'REF'
                braces = [g for g in groups if s[g[0]] == '{'][:1]
                stop = braces[0][1] + 1 if braces else b
                self._blank(a, stop)
                for k, c in enumerate(tok):
                    self.buf[a + k] = c
            elif name in HEAD_CMDS or name in LABEL_CMDS:
                braces = [g for g in groups if s[g[0]] == '{'][:1]
                if braces:
                    g = braces[0]
                    kind = 'label' if name in LABEL_CMDS else 'heading'
                    self.headings.append((kind, self._inline(s[g[0] + 1 : g[1]]), a))
                    self._blank(a, g[1] + 1)
                else:
                    self._blank(a, b)
                self.marks[a] = '¶'
            elif name == 'caption':
                braces = [g for g in groups if s[g[0]] == '{']
                self._blank(a, b)
                for g in groups:
                    if s[g[0]] == '[':
                        self._blank(g[0], g[1] + 1)
                if braces:
                    g = braces[0]
                    self.buf[g[0]] = ' '
                    if g[1] < len(self.buf):
                        self.buf[g[1]] = ' '
                    self.captions.append((g[0], g[1]))
                    self.marks[g[1]] = '¶'
                self.marks[a] = '¶'
            elif name in DROP_CMDS:
                stop = groups[-1][1] + 1 if groups else b
                self._blank(a, stop)
            elif name in FIRST_ARG_DROP:
                stop = groups[0][1] + 1 if groups else b
                self._blank(a, stop)
            elif name in DASH_CMDS:
                self._blank(a, b)
                self.buf[a] = '\u2014'
            elif name == 'item':
                self._blank(a, b)
                if groups and s[groups[0][0]] == '[':
                    self._blank(groups[0][0], groups[0][1] + 1)
                self.marks[a] = '§'
            elif name in ('par', 'newline'):
                self._blank(a, b)
                self.marks[a] = '¶'
            else:
                if name == 'textbf' and not self._in_caption(a):
                    self.bold.append(a)
                self._blank(a, b)
        # escapes and leftovers
        s = self._text()
        for m in re.finditer(r"\\[%&#$_{}]|\\[,;:! ]|\\\\|``|''|~|[{}]", s):
            t = m.group(0)
            a = m.start()
            if t in ('``', "''"):
                self.buf[a], self.buf[a + 1] = '"', ' '
            elif t[0] == '\\' and t[1] in '%&#$_{}':
                self.buf[a] = ' '
                if t[1] == '_':
                    self.buf[a + 1] = ' '
            else:
                self._blank(a, m.end())

    def _mark_display_ends(self):
        """A display that is followed by a capital letter ended its sentence."""
        for e in self._display_ends:
            j = e
            while j < len(self.buf) and self.buf[j].isspace():
                j += 1
            if j < len(self.buf) and self.buf[j].isupper():
                self.marks.setdefault(j, '¶')

    def _in_caption(self, off):
        return any(a <= off <= b for a, b in self.captions)

    @staticmethod
    def _inline(t):
        t = re.sub(r'\\(ref|cite\w*)\{[^}]*\}', 'REF', t)
        t = re.sub(r'\$[^$]*\$', 'MTH', t)
        t = re.sub(r'\\[A-Za-z]+\*?', ' ', t)
        return re.sub(r'\s+', ' ', re.sub(r'[{}~]', ' ', t)).strip()

    # --- paragraphs and sentences
    def _paragraphs(self):
        chars, offs, breaks = [], [], []
        run_start = None
        newlines = 0

        def flush_ws(at):
            nonlocal run_start, newlines
            if run_start is None:
                return
            if newlines >= 2:
                breaks.append(len(chars))
            elif chars and chars[-1] != ' ':
                chars.append(' ')
                offs.append(run_start)
            run_start, newlines = None, 0

        for i, c in enumerate(self.buf):
            mark = self.marks.get(i)
            if mark:
                flush_ws(i)
                breaks.append(len(chars))
                if mark == '§':
                    self._item_breaks.add(len(chars))
            if c.isspace():
                if run_start is None:
                    run_start = i
                if i in self._par_newlines:
                    newlines += 2
                continue
            flush_ws(i)
            if c in ',.;:)!?' and chars and chars[-1] == ' ':
                chars.pop()
                offs.pop()
            chars.append(c)
            offs.append(i)
        cuts = sorted(set([0] + breaks + [len(chars)]))
        paras = []
        for a, b in zip(cuts, cuts[1:]):
            text = ''.join(chars[a:b])
            lead = len(text) - len(text.lstrip())
            text = text.strip()
            if not re.search(r'[A-Za-z]{2}', text):
                continue
            p_off = offs[a + lead : a + lead + len(text)]
            paras.append((text, p_off, a in self._item_breaks))
        out = []
        for pi, (text, p_off, is_item) in enumerate(paras):
            sents = []
            for si, (sa, sb) in enumerate(_split_sentences(text)):
                so = p_off[sa:sb]
                sents.append(Sentence(text[sa:sb], so, pi, si, self._in_caption(so[0]), is_item))
            out.append(sents)
        return [p for p in out if p]


def _split_sentences(text):
    spans, start = [], 0
    for m in re.finditer(r'[.!?]["\')\]]*(?=\s+["(]?[A-Z0-9]|\s+\([a-z]\)|\s*$)', text):
        end = m.end()
        if text[m.start()] == '.':
            prev = re.search(r'([A-Za-z.]+)$', text[start : m.start()])
            tok = prev.group(1).lower() if prev else ''
            if (
                tok in ABBREV
                or tok.endswith('e.g')
                or tok.endswith('i.e')
                or re.fullmatch(r'[a-z]', tok)
                and prev.group(1).isupper()
            ):
                continue
            if re.search(r'\d$', text[start : m.start()]) and re.match(r'\d', text[end:].lstrip()[:1] or 'x'):
                continue
        seg = text[start:end].strip()
        if seg:
            lead = len(text[start:end]) - len(text[start:end].lstrip())
            spans.append((start + lead, end))
        start = end
    tail = text[start:].strip()
    if tail:
        lead = len(text[start:]) - len(text[start:].lstrip())
        spans.append((start + lead, len(text)))
    return spans


# ----------------------------------------------------------------------------------------------
# Rules.


def _words(text):
    return [w for w in WORD.findall(text) if w != 'CITE']


def _has_verb(words):
    for w in words:
        lw = w.lower()
        if lw in VERBISH or (len(lw) > 4 and lw.endswith('ed')):
            return True
    return False


def _line(raw, off):
    return raw.count('\n', 0, off) + 1


def lint_text(raw, name='<text>', only=None):
    """All hits in one file's LaTeX source."""
    doc = Prose(raw)
    hits = []
    active = [r for r in RULES if only is None or r.id in only]

    def add(rule, sent, a, b, text=None, offs=None):
        text = sent.text if text is None else text
        offs = sent.offs if offs is None else offs
        off = offs[min(a, len(offs) - 1)]
        hits.append(Hit(name, _line(raw, off), rule.id, rule.severity, text[a:b], _short(sent.text)))

    for para in doc.paragraphs:
        soft = []
        for sent in para:
            t = sent.text
            for rule in active:
                if rule.scope not in ('sentence', 'first', 'soft', 'prose') or rule.regex is None:
                    continue
                if rule.scope == 'prose' and sent.item:
                    continue
                if rule.scope == 'first' and (sent.index != 0 or sent.caption):
                    continue
                if rule.body_only and sent.caption:
                    continue
                if rule.allow_re and rule.allow_re.search(t):
                    continue
                for m in rule.regex.finditer(t):
                    if rule.scope == 'soft':
                        soft.append((rule, sent, m.start(), m.end()))
                    else:
                        add(rule, sent, m.start(), m.end())
            words = _words(t)
            if (
                _on('C19', active)
                and len(words) <= 4
                and not sent.item
                and not sent.caption
                and not _has_verb(words)
                and re.search(r'[.!]$', t)
                and not re.search(r'\bREF\b|MTH|NUM', t)
            ):
                add(RULES_BY_ID['C19'], sent, 0, len(t))
            if _on('C20', active) and len(words) > LONG_SENTENCE_WORDS:
                add(RULES_BY_ID['C20'], sent, 0, len(t))
            if _on('C23', active):
                noms = [w for w in words if NOMINAL.match(w.lower())]
                if len(noms) >= 4 and len(noms) >= 0.2 * len(words):
                    add(RULES_BY_ID['C23'], sent, 0, len(t))
            if _on('S08', active) and not sent.caption and len(NUMBER.findall(t)) >= NUMBERS_PER_SENTENCE:
                add(RULES_BY_ID['S08'], sent, 0, len(t))
        ptext, poffs, owner = '', [], []
        for sent in para:
            if ptext:
                ptext += ' '
                poffs.append(sent.offs[0])
                owner.append(sent)
            ptext += sent.text
            poffs += sent.offs
            owner += [sent] * len(sent.text)
        for rule in active:
            if rule.scope == 'paragraph' and not (rule.allow_re and rule.allow_re.search(ptext)):
                for m in rule.regex.finditer(ptext):
                    s0 = owner[m.start()]
                    if not (rule.body_only and s0.caption):
                        add(rule, s0, m.start(), m.end(), ptext, poffs)
        if len(soft) >= SOFT_PER_PARAGRAPH:
            for rule, sent, a, b in soft:
                add(rule, sent, a, b)
        if _on('R03', active) and len(para) >= 3:
            first, last = _content(para[0].text), _content(para[-1].text)
            if first and last and len(first & last) / len(first | last) >= RESTATE_OVERLAP:
                add(RULES_BY_ID['R03'], para[-1], 0, len(para[-1].text))
        if _on('S04', active):
            lo, hi = para[0].offs[0], para[-1].offs[-1]
            n = sum(1 for o in doc.bold if lo - 9 <= o <= hi)
            if n > 1:
                add(RULES_BY_ID['S04'], para[0], 0, len(para[0].text))

    for rule in active:
        if rule.scope == 'raw':
            for m in rule.regex.finditer(doc.nocomment):
                a = doc.nocomment.rfind('\n', 0, m.start()) + 1
                b = doc.nocomment.find('\n', m.end())
                line_text = doc.nocomment[a : b if b >= 0 else None].strip()
                hits.append(Hit(name, _line(raw, m.start()), rule.id, rule.severity, m.group(0), _short(line_text)))

    for kind, text, off in doc.headings:
        line = _line(raw, off)
        if _on('S01', active) and kind == 'heading' and _title_case(text):
            hits.append(Hit(name, line, 'S01', 'error', text, text))
        if _on('S02', active) and RULES_BY_ID['S02'].regex.search(text):
            hits.append(Hit(name, line, 'S02', 'error', text, text))
    hits.sort(key=lambda h: (h.file, h.line, h.rule))
    return hits, doc


def _on(rid, active):
    return any(r.id == rid for r in active)


def _content(text):
    return {w.lower() for w in _words(text) if w.lower() not in STOP and len(w) > 2 and w not in ('REF',)}


def _title_case(text):
    words = [w for w in re.findall(r"[A-Za-z][\w'-]*", text) if w not in ('REF', 'MTH', 'NUM')]
    rest = [w for w in words[1:] if w.lower() not in TITLE_SMALL and not w.isupper()]
    return len(rest) >= 2 and all(w[0].isupper() for w in rest)


def _short(t, n=220):
    return t if len(t) <= n else t[: n - 3] + '...'


# ----------------------------------------------------------------------------------------------
# Files and output.


def tex_files(paths, exclude):
    out = []
    for p in paths:
        p = Path(p).expanduser()
        root = p if p.is_dir() else p.parent
        cands = sorted(p.rglob('*.tex')) if p.is_dir() else [p]
        for f in cands:
            rel = f.relative_to(root).as_posix()
            if any(
                fnmatch.fnmatch(rel, pat)
                or rel.endswith('/' + pat)
                or rel == pat
                or fnmatch.fnmatch(f.as_posix(), '*/' + pat)
                for pat in exclude
            ):
                continue
            out.append(f)
    return out


def counts(hits):
    c = Counter((h.rule, h.severity) for h in hits)
    return {
        rid: {'error': c[(rid, 'error')], 'warn': c[(rid, 'warn')]}
        for rid in RULES_BY_ID
        if c[(rid, 'error')] or c[(rid, 'warn')]
    }


SPECIAL_TEXT = {
    'V17': 'any of the soft words; reported only when a paragraph holds %d or more of them' % SOFT_PER_PARAGRAPH,
    'C06': 'the regex runs over the whole paragraph, so it sees the two-sentence form',
    'F08': 'the regex runs over the whole paragraph, so it sees the two-sentence form',
    'C19': 'a sentence of four words or fewer with no finite verb, outside captions and list items',
    'C20': 'a sentence of more than %d words' % LONG_SENTENCE_WORDS,
    'C21': 'the regex runs on the first sentence of each paragraph only',
    'C22': 'skips captions and list items, where a label and a colon define a term',
    'C23': 'four or more -tion, -ment, -ness, -ity, -ance or -ence nouns, making up a fifth of the words',
    'R03': 'content-word overlap (Jaccard) of %.1f or more between the first and last sentence of a paragraph '
    'of three or more sentences' % RESTATE_OVERLAP,
    'S01': 'a heading whose words after the first, minus short function words and acronyms, are all capitalised',
    'S02': 'the regex runs on \\leadin and \\paragraph labels and on headings',
    'S04': 'two or more \\textbf in one paragraph outside captions',
    'S08': '%d or more numeric literals or math with digits in one sentence outside captions' % NUMBERS_PER_SENTENCE,
    'S09': 'the regex runs on the source with comments removed',
}


def doc_markdown():
    """The rule tables for docs/CHATBOT_PATTERNS.md."""
    lines = []
    for g in GROUPS:
        lines += [
            '',
            f'### {GROUP_TITLES[g]}',
            '',
            '| Id | Severity | Pattern | Example | Plain rewrite |',
            '|---|---|---|---|---|',
        ]
        for r in RULES:
            if r.group == g:
                ex = r.example.replace('|', '\\|')
                rw = r.rewrite.replace('|', '\\|')
                lines.append(f'| {r.id} | {r.severity} | {r.title} | {ex} | {rw} |')
    lines += [
        '',
        '### Detection rules',
        '',
        'Regexes are case-insensitive unless the rule says otherwise.',
        '',
        '| Id | Rule |',
        '|---|---|',
    ]
    for r in RULES:
        parts = []
        if r.pattern:
            parts.append('`' + r.pattern.replace('|', '\\|') + '`' + (' (case-sensitive)' if r.case else ''))
        if r.id in SPECIAL_TEXT:
            parts.append(SPECIAL_TEXT[r.id])
        if r.allow:
            parts.append('dropped when the sentence matches `' + r.allow.replace('|', '\\|') + '`')
        if r.body_only and r.id not in SPECIAL_TEXT:
            parts.append('skips captions')
        if r.source:
            parts.append('source: ' + r.source)
        lines.append(f'| {r.id} | ' + '; '.join(parts) + ' |')
    return '\n'.join(lines).lstrip('\n')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        '--paths',
        nargs='+',
        default=[os.environ.get('STAKES_PAPER', '~/work/papers/stakes')],
        help='LaTeX files or folders to read (default: $STAKES_PAPER, else ~/work/papers/stakes)',
    )
    ap.add_argument(
        '--exclude',
        nargs='*',
        default=list(DEFAULT_EXCLUDE),
        help='glob patterns relative to each path (default: the abstract, the introduction, worktree/, tmp/)',
    )
    ap.add_argument('--json', action='store_true', help='print hits and counts as JSON')
    ap.add_argument('--rules', nargs='*', help='only these rule ids')
    ap.add_argument(
        '--fail-on',
        choices=('error', 'warn', 'none'),
        default='error',
        help='lowest severity that makes the exit status 1',
    )
    ap.add_argument('--doc', action='store_true', help='print the rule table as Markdown and exit')
    a = ap.parse_args(argv)
    if a.doc:
        print(doc_markdown())
        return 0
    files = tex_files(a.paths, a.exclude)
    hits, words = [], 0
    for f in files:
        h, d = lint_text(f.read_text(encoding='utf-8', errors='replace'), str(f), set(a.rules) if a.rules else None)
        hits += h
        words += sum(len(_words(s.text)) for s in d.sentences)
    cnt = counts(hits)
    soft = sum(1 for h in hits if h.rule == 'V17')
    if a.json:
        print(
            json.dumps(
                {
                    'files': [str(f) for f in files],
                    'words': words,
                    'counts': cnt,
                    'soft_per_1000_words': round(1000 * soft / max(words, 1), 2),
                    'hits': [h.as_dict() for h in hits],
                },
                indent=1,
            )
        )
    else:
        for h in hits:
            print(f'{h.file}:{h.line}: {h.severity} {h.rule} ({RULES_BY_ID[h.rule].title}) [{h.match}] {h.sentence}')
        print(
            f'\n{len(files)} files, {words} words, {len(hits)} hits '
            f'({sum(h.severity == "error" for h in hits)} error, {sum(h.severity == "warn" for h in hits)} warn)'
        )
        print(f'{"rule":<5} {"error":>6} {"warn":>6}  title')
        for rid, c in cnt.items():
            print(f'{rid:<5} {c["error"]:>6} {c["warn"]:>6}  {RULES_BY_ID[rid].title}')
        print(f'soft vocabulary (V17): {1000 * soft / max(words, 1):.2f} per 1,000 words')
    worst = {'error': ('error',), 'warn': ('error', 'warn'), 'none': ()}[a.fail_on]
    return 1 if any(h.severity in worst for h in hits) else 0


if __name__ == '__main__':
    sys.exit(main())
