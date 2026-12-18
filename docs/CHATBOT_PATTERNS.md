# Chatbot patterns in prose

This page lists the words and constructions that mark text as chatbot output, with a plain rewrite for each.
The paper must read as the authors' own work, so we remove these patterns from every section we write.
`scripts/lint_prose.py` flags them in the LaTeX source, and the tables below come from its rule list.
`python scripts/lint_prose.py --doc` prints them, and a test fails when this page and the script disagree.

## How to read a hit

Each hit gives the file and line, the rule id, a severity and the sentence.

- **error**: fix it. The phrase has no place in a paper.
- **warn**: judge it in context. The phrase has legitimate scientific uses, and we rewrite it only when it reads as filler.

A hit is a prompt to rewrite. It is not evidence that a model wrote the text.
The measured word lists describe whole corpora and identify no single author (Kobak et al.).

## What the linter reads

The linter reads prose only.
It skips the preamble, comments, math, tables, TikZ, verbatim blocks and `\Description` alt text.
It also skips the arguments of `\cite`, `\ref`, `\label` and `\includegraphics`.
Captions and list items are prose and are read.
By default it skips `sections/abstract.tex` and `sections/introduction.tex`, which hold the authors' own wording.

```
python scripts/lint_prose.py --paths ~/work/papers/stakes
python scripts/lint_prose.py --paths ~/work/papers/stakes/sections/results.tex --json
python scripts/lint_prose.py --paths ~/work/papers/stakes --exclude          # read every file
python scripts/lint_prose.py --rules P01 C05 F01                              # a few rules only
```

The exit status is 1 when a hit at or above `--fail-on` is found (default `error`).

## What it never flags

- Formal or academic register in general, and correct grammar.
- A transition word on its own, such as "consequently".
- Content words that rose in use for real reasons, such as "convolutional".
- The common-set words of Kobak et al.: "potential", "findings", "within", "across", "particularly", "exhibited".
- Technical senses: "loss landscape", "robust to", "not significant", "without loss of generality", "Here we show", number ranges such as `1--5`, and LaTeX quotes.
- A bare "rather than" or "aligns with". These are normal English.

Soft words such as "crucial", "notably" and "leverage" are reported only when two or more share a paragraph.

## Sources

The measured word lists come from these studies.

- Kobak et al., excess vocabulary in 14M PubMed abstracts: https://arxiv.org/abs/2406.07016
- Juzek and Ward, focal words of LLM output (COLING 2025): https://arxiv.org/abs/2412.11385
- Liang et al., LLM-modified sentences in papers and peer reviews: https://arxiv.org/abs/2404.01268 and https://arxiv.org/abs/2403.07183
- Reinhart et al., grammatical features of LLM text (PNAS): https://arxiv.org/abs/2410.16107
- Sun et al., idiosyncrasies of LLMs (ICML 2025): https://arxiv.org/abs/2502.12150
- Czuma, em dashes in medRxiv preprints: https://arxiv.org/abs/2603.27006

The construction-level patterns come from an editors' field guide and from practitioner reports.
These sources give no frequency ratios, except where the Graphite study measured a phrase.

- Wikipedia, Signs of AI writing: https://en.wikipedia.org/wiki/Wikipedia:Signs_of_AI_writing
- Anthropic, prompting guides on mannered prose and narration: https://platform.claude.com/docs/en/build-with-claude/prompt-engineering/claude-prompting-best-practices
- Graphite, AI tells study: https://graphite.io/five-percent/research/ai-tells
- Arize, on Claude's writing: https://arize.com/blog/anthropic-says-it-fixed-claudes-writing/
- Practitioner lists of Claude tells (anecdotal): https://slhck.info/software/2026/06/22/claudish.html, https://news.ycombinator.com/item?id=50742736, https://github.com/anthropics/claude-code/issues/77136

The authors' own banned list adds em dashes, clefts, aphorisms, "X, not Y" punch lines, fragments for effect, personification, ornate connectives, justification of standard practice, process history and numbers in body prose.
These rules are marked "user style".

## Patterns

### Vocabulary

| Id | Severity | Pattern | Example | Plain rewrite |
|---|---|---|---|---|
| V01 | error | delve | We delve into the mechanism. | We examine the mechanism. |
| V02 | error | underscore as a verb | This underscores the need for care. | This shows that care is needed. |
| V03 | error | showcase | showcasing strong performance | with strong performance |
| V04 | error | tapestry, realm | in the realm of interpretability | in interpretability |
| V05 | error | intricate, intricacies | the intricate interplay of layers | how the layers interact |
| V06 | error | meticulous | a meticulously curated dataset | a dataset we checked by hand |
| V07 | error | pivotal | plays a pivotal role | drives the effect |
| V08 | error | garner, boast, groundbreaking | The dataset boasts a million rows. | The dataset has a million rows. |
| V09 | error | foster, cultivate | fostering trust in the score | so that users can trust the score |
| V10 | error | multifaceted, nuanced | a multifaceted problem | a problem with three parts |
| V11 | error | promotional adjectives | a remarkably versatile probe | a probe that works on four sets |
| V12 | error | abstract landscape | the evolving landscape of AI safety | recent AI safety work |
| V13 | error | resonate, quietly | The fix quietly changes the score. | The fix changes the score. |
| V14 | error | hype adverbs | The probe undoubtedly works. | The probe works on all four sets. |
| V15 | error | inflated collocations | This provides valuable insights. | This shows that the order forms in pretraining. |
| V16 | warn | sentence-initial Additionally | Additionally, we fit a second probe. | We also fit a second probe. |
| V17 | warn | soft vocabulary in density | Notably, we leverage a comprehensive set that enhances the probe. | We use a set of 372 tasks. The probe gains accuracy. |

### Constructions

| Id | Severity | Pattern | Example | Plain rewrite |
|---|---|---|---|---|
| C01 | error | significance inflation | Stakes play a key role in safety. | Stakes change how the model answers. |
| C02 | error | superficial -ing tail | The probe transfers, highlighting its generality. | The probe transfers to all four sets. |
| C03 | warn | soft -ing tail | The score rises, reflecting the label. | The score rises with the label. |
| C04 | warn | copula avoidance | The shuffle serves as a control. | The shuffle is a control. |
| C05 | error | "X, not Y" punch line | It is a topology, not a genre. | It is a topology. |
| C06 | error | "It is not X. It is Y." | It is not a bug. It is the design. | The design causes it. |
| C07 | warn | not only / not just | The score is not only fast but also cheap. | The score is fast and cheap. |
| C08 | error | rather than merely | We test it rather than merely assume it. | We test it. |
| C09 | warn | rule of three with abstract nouns | It brings clarity, transparency, and accountability. | Auditors can read the score. |
| C10 | error | vague attribution | Researchers argue that probes are fragile. | Probes fail under paraphrase, with the citation. |
| C11 | warn | challenges-and-outlook formula | Despite these challenges, the score holds promise. | The score fails on long prompts. |
| C12 | error | "it is worth noting" | It is worth noting that the probe is linear. | The probe is linear. |
| C13 | error | prompt-referring hedges | Based on the provided text, the score is linear. | The score is linear. |
| C14 | warn | hedge stack | This may potentially suggest a trend. | This suggests a trend. |
| C15 | error | cleft | What the test does is compare two probes. | The test compares two probes. |
| C16 | warn | it-cleft | It is the variance that drives the gap. | The variance drives the gap. |
| C17 | error | ornate connective | The probe is linear; hence it is cheap. | The probe is linear, so it is cheap. |
| C18 | error | aphorism | Neither half stands alone. | A complete audit reports both halves. |
| C19 | error | punchy fragment | Not a detail. A design decision. | The choice of layer changes the result. |
| C20 | warn | long sentence | A sentence of more than thirty words. | Two short sentences. |
| C21 | warn | hypothetical setup opener | A probe could in principle read stakes. | We fit a probe that reads stakes. |
| C22 | warn | colon reveal | The catch: the probe is linear. | The probe is linear. |
| C23 | warn | nominalization density | The utilization of the implementation enables the facilitation of evaluation. | We use the code to evaluate. |

### Punctuation

| Id | Severity | Pattern | Example | Plain rewrite |
|---|---|---|---|---|
| P01 | error | em dash | The fix is simple --- rerun it. | The fix is simple. Rerun it. |
| P02 | error | curly quotes, emoji, tracking links | “stakes” | ``stakes'' |
| P03 | error | exclamation mark | The probe works! | The probe works. |
| P04 | warn | semicolon chain | It is linear; it is cheap; it transfers. | It is linear and cheap. It transfers. |
| P05 | warn | rhetorical question | Why does this matter? | State the answer. |

### Metaphor and personification

| Id | Severity | Pattern | Example | Plain rewrite |
|---|---|---|---|---|
| M01 | error | Claude stock metaphors | These numbers carry the argument. | These numbers support the claim. |
| M02 | warn | stock academic metaphors | This sheds light on the probe. | This shows what the probe reads. |
| M03 | error | personified abstraction | The statistic wants a large sample. | The statistic needs a large sample. |
| M04 | warn | verbs used as metaphor | The gap surfaces in long prompts. | The gap appears in long prompts. |

### Filler and hedges

| Id | Severity | Pattern | Example | Plain rewrite |
|---|---|---|---|---|
| F01 | error | the honest family | The honest answer is that it fails. | It fails. |
| F02 | warn | genuine | a genuine improvement | an improvement |
| F03 | error | salience flag | This matters because probes are cheap. | Probes are cheap. |
| F04 | error | emphatic intensifier | This is wrong, full stop. | This is wrong. |
| F05 | warn | soft intensifier | The probe is really linear. | The probe is linear. |
| F06 | error | signpost and teaser | Here's the part that surprises people. | The probe also reads tense. |
| F07 | warn | without losing | It is fast without sacrificing accuracy. | It is fast and accurate. |
| F08 | error | "No X. No Y." | No labels. No tuning. | It needs neither labels nor tuning. |

### Restatement

| Id | Severity | Pattern | Example | Plain rewrite |
|---|---|---|---|---|
| R01 | warn | restating connective | In other words, the probe is linear. | Delete the restated sentence. |
| R02 | warn | summary opener | Overall, the probe works. | Delete it, or keep one in the conclusion. |
| R03 | warn | paragraph ends by restating its opener | A paragraph whose last sentence repeats its first. | Delete the last sentence. |

### Scaffolding

| Id | Severity | Pattern | Example | Plain rewrite |
|---|---|---|---|---|
| S01 | error | Title Case heading | Results On Cross Model Transfer | Results on cross-model transfer |
| S02 | error | scaffolding label | Setup: | What to compare. |
| S03 | error | inline scaffolding label | Takeaway: the probe is linear. | The probe is linear. |
| S04 | warn | more than one bold term in a paragraph | A paragraph with three \textbf terms. | Bold one term, at its definition. |
| S05 | error | file path or provenance in prose | Generated by scripts/fit.py. | Delete it. |
| S06 | warn | process history | We first tried a deeper probe, which crashed. | Delete it. |
| S07 | warn | justification of standard practice | Following standard practice, we use five folds. | We use five folds. |
| S08 | warn | numbers in body prose | The probe reaches 0.91 on one set and 0.84 on another. | Point at the table. |
| S09 | warn | bold inline-header list item | \item \textbf{Speed:} the probe is fast. | \item The probe is fast. |

### Chat leakage

| Id | Severity | Pattern | Example | Plain rewrite |
|---|---|---|---|---|
| D01 | error | chat phrases | Let me know if you want more. | Delete it. |
| D02 | error | AI self-reference | As an AI, I cannot verify this. | Delete it. |
| D03 | error | placeholder | [Insert citation] | The citation. |
| D04 | error | narration of own actions | Let me now check the layer. | We vary the layer. |
| D05 | error | Markdown in LaTeX | **stakes** | \textbf{stakes} |

### Detection rules

Regexes are case-insensitive unless the rule says otherwise.

| Id | Rule |
|---|---|
| V01 | `\bdelv(e\|es\|ed\|ing)\b`; source: Kobak; Juzek-Ward; Wikipedia |
| V02 | `\bunderscor(e\|es\|ed\|ing)\b`; source: Kobak; Juzek-Ward |
| V03 | `\bshowcas(e\|es\|ed\|ing)\b`; source: Kobak; Juzek-Ward; Liang |
| V04 | `\btapestr(y\|ies)\b\|\brealms?\b`; source: Wikipedia; Liang; Juzek-Ward |
| V05 | `\bintrica(te\|cies\|cy)\b`; source: Liang (reviews); Juzek-Ward |
| V06 | `\bmeticulous(ly)?\b`; source: Liang (reviews); Kobak |
| V07 | `\bpivotal\b`; source: Liang; Kobak |
| V08 | `\bgarner(s\|ed\|ing)?\b\|\bboast(s\|ed\|ing)?\b\|\bground-?breaking\b`; source: Juzek-Ward |
| V09 | `\bfoster(s\|ed\|ing)?\b\|\bcultivat(e\|es\|ed\|ing)\b`; source: Wikipedia |
| V10 | `\bmultifaceted\b\|\bnuanced\b`; source: Kobak; Wikipedia |
| V11 | `\b(vibrant\|profound(ly)?\|renowned\|nestled\|in the heart of\|diverse array\|commitment to\|seamless(ly)?\|holistic\|unprecedented\|remarkabl[ey]\|versatile\|innovative(ly)?\|commendable\|laudable\|admirable\|noteworthy\|ingenious\|invaluable\|game-?chang(er\|ing)\|cutting-edge)\b`; source: Wikipedia; Liang appendix |
| V12 | `\b(evolving\|research\|broader\|current\|rapidly \w+\|AI\|safety\|policy) landscape\b`; dropped when the sentence matches `\bloss landscape\b`; source: Wikipedia |
| V13 | `\bresonat(e\|es\|ed\|ing)\b\|\bquietly\b`; source: Wikipedia; Graphite via Inc. |
| V14 | `\b(undoubtedly\|undeniably\|impressively\|compellingly\|aptly\|innovatively)\b`; source: Liang appendix |
| V15 | `\bcrucial (role\|importance)\b\|\b(valuable\|key\|deeper\|novel) insights?\b\|\bcomprehensive (overview\|understanding\|analysis\|evaluation\|study)\b\|\bsignificant (advancements?\|impact\|role\|strides)\b`; source: Kobak common set |
| V16 | `(^\|[.!?]\s+)Additionally,` (case-sensitive); source: Kobak; Wikipedia |
| V17 | `\b(interplay\|crucial(ly)?\|notably\|comprehensive\|enhanc(e\|es\|ed\|ing)\|leverag(e\|es\|ed\|ing)\|advancements?\|elucidat\w*\|delineat\w*\|accentuat\w*\|adept\|surpass(es\|ed\|ing)?\|deliberate(ly)?\|emphasiz(e\|es\|ed\|ing)\|aligns? (well )?with\|effectively\|intriguing(ly)?\|robust(ly)? (framework\|approach\|method\|solution\|performance))\b`; any of the soft words; reported only when a paragraph holds 2 or more of them; source: Kobak common set; Liang appendix; Wikipedia |
| C01 | `\bstands as\b\|\bserves as an? (testament\|reminder)\b\|\bis an? (testament\|reminder)\b\|\bplays? an? (crucial\|pivotal\|vital\|key\|central\|critical\|important\|significant) role\b\|\b(crucial\|pivotal\|vital) moment\b\|\bsetting the stage\b\|\bmarks? an? (shift\|turning point)\b\|\breflects? (a )?broader\b\|\bindelible\b\|\bdeeply rooted\b\|\bfocal point\b\|\bpav(e\|es\|ed\|ing) the way\b\|\bin today's\b\|\ba testament to\b`; source: Wikipedia |
| C02 | `,\s+(highlighting\|underscoring\|showcasing\|symbolizing\|fostering\|cementing\|paving the way)\b`; source: Wikipedia; Reinhart et al. |
| C03 | `,\s+(emphasizing\|reflecting\|ensuring\|contributing to\|enhancing)\b`; source: Wikipedia |
| C04 | `\b(serves\|functions\|stands\|operates\|acts) as (a\|an\|the)\b`; source: Wikipedia |
| C05 | `,\s+not\s+(a \|an \|the )?[\w-]+( [\w-]+){0,2}[.!]$`; dropped when the sentence matches `not (significant\|shown\|reported\|used\|included\|available\|zero\|negative\|positive)\b`; source: Wikipedia; Arize; GitHub claude-code #77136 |
| C06 | `\b(it\|this\|that)( is\|'s) not\b[^.]{1,60}[.;,]\s*(it\|this\|that)( is\|'s)\b\|\bisn'?t just\b`; the regex runs over the whole paragraph, so it sees the two-sentence form; source: Wikipedia; Graphite |
| C07 | `\bnot (just\|only\|merely\|simply)\b[^.]{0,80}\bbut( also)?\b`; source: Wikipedia |
| C08 | `\brather than (merely\|simply\|just)\b\|\bshould be (treated\|read\|seen\|understood) as\b[^.]{0,60}\brather than\b`; source: Graphite; Wikipedia |
| C09 | `\b\w+(tion\|ity\|ness\|ment\|ence\|ency\|ance\|ancy\|ism)s?, \w+(tion\|ity\|ness\|ment\|ence\|ency\|ance\|ancy\|ism)s?,? and \w+(tion\|ity\|ness\|ment\|ence\|ency\|ance\|ancy\|ism)s?\b`; source: Wikipedia; Arize |
| C10 | `\b(experts\|observers\|critics\|researchers\|scholars\|commentators\|many) (argue\|note\|believe\|suggest\|have (noted\|argued\|cited\|suggested))\b\|\bseveral (sources\|studies\|works)\b\|\bstudies (show\|have shown)\b`; dropped when the sentence matches `\bCITE\b`; source: Wikipedia |
| C11 | `\bdespite (these\|its\|the\|such) (challenges\|limitations\|caveats)\b\|\bfuture (outlook\|directions)\b\|\bremains to be seen\b\|\bexciting (avenues?\|directions?\|opportunit\w+)\b`; source: Wikipedia |
| C12 | `\bit('s\| is) (important\|worth\|crucial\|essential\|key\|interesting) (to (note\|mention\|emphasi[sz]e\|stress\|remember\|highlight\|point out)\|noting\|mentioning\|stating)\b\|\bworth (noting\|naming\|knowing\|stating plainly\|mentioning\|emphasi[sz]ing)\b`; source: Wikipedia; Graphite |
| C13 | `\bbased on (the )?(available\|provided) (information\|sources\|text\|context\|data)\b\|\bbased on the provided\b\|\baccording to the (provided )?(text\|context\|passage\|document)\b\|\bnot widely (documented\|available)\b\|\bspecific details are limited\b`; source: Sun et al.; Wikipedia |
| C14 | `\b(may\|might\|could\|possibly\|potentially\|perhaps\|arguably\|somewhat\|seems?\|appears?)\s+(\w+\s+)?(possibly\|potentially\|perhaps\|arguably\|somewhat\|suggests?\|indicates?\|(seem\|appear)s? to)\b`; source: Graphite; GitHub #77136 |
| C15 | `^What (\w+ ){1,6}(is\|was\|does\|did\|matters)\b\|\bThe (thing\|reason\|point\|question\|one thing\|part) (that \|which )?[^.]{0,40}\bis (that\|whether\|how\|why)\b\|\bis what (makes\|drives\|matters\|separates\|lets\|gives\|counts)\b` (case-sensitive); dropped when the sentence matches `\?$`; source: user style |
| C16 | `\b[Ii]t (is\|was) (only )?(the\|this\|these\|those\|our\|their\|its\|precisely\|exactly) [^,.;]{1,50}? (that\|which\|who) ` (case-sensitive); source: user style |
| C17 | `\b(thereby\|wherein\|whereby\|moreover\|furthermore\|hence\|thence\|therein\|henceforth\|notwithstanding\|heretofore)\b`; source: user style |
| C18 | `\b(stands\|works\|holds) alone\b\|\bis only as \w+ as\b\|\bless is more\b\|\bthe map is not the\b\|\bless like an? \w+ and more like\b`; source: user style; Graphite |
| C19 | a sentence of four words or fewer with no finite verb, outside captions and list items; source: explainx; user style |
| C20 | a sentence of more than 30 words; source: user style |
| C21 | `^(One (might\|could\|may\|would)\|(A\|An\|The\|Some\|Any\|Such an?) [\w-]+( [\w-]+){0,3} (could\|might\|would)\|Suppose\|Imagine\|Picture\|Consider an? \|If (we\|one\|a\|an) [^,]{0,60}, (it\|they\|one\|we) (could\|might\|would))\b`; the regex runs on the first sentence of each paragraph only; source: task brief |
| C22 | `^[A-Z][\w'-]*( [\w'-]+){0,3}: [a-zA-Z]\|;\s+in practice,`; skips captions and list items, where a label and a colon define a term; source: HN; explainx |
| C23 | four or more -tion, -ment, -ness, -ity, -ance or -ence nouns, making up a fifth of the words; source: Reinhart et al. |
| P01 | `\u2014\|(?<!-)---(?!-)\|(?<=[A-Za-z)]) -- (?=[A-Za-z(])` (case-sensitive); source: Wikipedia; Czuma; Arize; user style |
| P02 | `[“”‘’🌀-🫿☀-➿]\|utm_source=` (case-sensitive); source: Wikipedia |
| P03 | `(?<=\w)!`; source: chat register |
| P04 | `;[^;]*;`; source: GitHub #77136 |
| P05 | `\?$`; skips captions; source: Graphite |
| M01 | `\bload[- ]bearing\b\|\b(carr(y\|ies\|ied)\|does\|do) the (argument\|weight\|load\|heavy lifting)\b\|\bearns? its (keep\|place)\b\|\ba dial worth\b\|\bthe unlock\b\|\bsmoking gun\b\|\bbelt[- ]and[- ]suspenders\b\|\bmoves? the needle\b\|\btells the (whole )?story\b\|\bwearing an? [\w']+ clothing\b\|\bdressed (up )?as\b\|\bthe (trap\|catch\|kicker) is\b`; source: Anthropic prompting guide; HN; developersdigest |
| M02 | `\bsheds? (new )?light on\b\|\bthrough the lens of\b\|\ba window into\b\|\bpaints? an? (\w+ )?picture\b\|\bdeep dive\b\|\bdouble-edged sword\b\|\bnorth star\b\|\bsilver bullet\b\|\btip of the iceberg\b\|\blow-hanging fruit\b\|\bnavigat(e\|es\|ing) the\b\|\bat the end of the day\b\|\bunlock(s\|ed\|ing)?\b`; source: Wikipedia |
| M03 | `\b(the\|this\|that\|each\|every\|our\|its) (data\|datum\|result\|metric\|statistic\|score\|probe\|number\|evidence\|test\|analysis\|figure\|table\|estimate\|curve\|direction\|signal\|gap\|effect\|readout\|label\|method)s? (wants?\|refuses?\|insists?\|tells? us\|knows?\|believes?\|hides?\|cares?\|tries to\|decides?\|prefers?\|demands?\|hopes?\|fears?\|remembers?\|forgets?\|chooses?\|sees?\|notices?\|likes?\|hates?)\b`; source: user style; Anthropic |
| M04 | `\b(result\|score\|gap\|effect\|claim\|point\|argument\|finding\|value\|number\|estimate\|signal\|difference\|metric)s? (lands?\|landed\|settles?\|settled\|surfaces?\|surfaced\|sits?\|sat)\b`; source: Anthropic; GitHub #77136 |
| F01 | `\bhonest(ly)?\b\|\bfrankly\b\|\btruly\b\|\bgenuinely\b\|\bthe real (question\|point\|issue\|story)\b\|\bto be (clear\|fair\|honest)\b\|\bstated fairly\b`; source: Arize; Graphite; HN |
| F02 | `\bgenuine\b`; source: Graphite |
| F03 | `(^\|[.;:]\s+)(this\|that\|it) matters\b\|, which matters\b\|\bmatters (because\|more than\|here\|most)\b\|\bThe one thing\b\|\bwhat matters\b`; source: Arize; Graphite |
| F04 | `\b(every single\|single most\|absolutely\|incredibly\|literally\|basically)\b\|,\s*(full stop\|period)\s*[.]`; source: Graphite; HN |
| F05 | `\b(really\|obviously\|actually\|essentially\|simply put\|put simply\|in short\|of course)\b`; source: Graphite |
| F06 | `\bHere'?s (the\|what\|why\|how\|where)\b\|\bHere is (the\|what\|why\|how\|a)\b\|\bThe (key\|short\|real\|main) (point\|answer\|part\|thing\|takeaway\|insight) is\b\|\b(the\|key) takeaway\b\|\bbottom line\b\|\bLet'?s (look\|dig\|break\|unpack\|explore\|turn\|see)\b`; dropped when the sentence matches `\bHere,? we\b`; source: Anthropic; Arize; Wikipedia |
| F07 | `\bwithout (losing\|sacrificing\|compromising)\b`; source: Graphite |
| F08 | `\bNo \w+[.,] No \w+` (case-sensitive); the regex runs over the whole paragraph, so it sees the two-sentence form; source: HN; Wikipedia |
| R01 | `\b(in other words\|that is to say\|put differently\|to put it another way\|said differently\|stated differently)\b`; source: Anthropic prompting guide |
| R02 | `^(In (summary\|conclusion\|short\|sum)\|Overall\|To summari[sz]e\|Taken together\|All in all\|The upshot)\b`; source: Wikipedia; Anthropic |
| R03 | content-word overlap (Jaccard) of 0.5 or more between the first and last sentence of a paragraph of three or more sentences; source: Anthropic prompting guide |
| S01 | a heading whose words after the first, minus short function words and acronyms, are all capitalised; source: user style |
| S02 | `^(Setup\|Decision \d+\|Step \d+\|Note\|Key (idea\|point\|insight\|takeaway)s?\|TL;?DR\|Takeaways?\|Bottom line\|Verdict\|Honest caveat\|Why (it\|this) matters\|What (changed\|holds up\|was wrong\|we found)\|Revised\|Retracted)[.:]?$`; the regex runs on \leadin and \paragraph labels and on headings; source: user style; explainx |
| S03 | `^(Setup\|Takeaway\|Caveat\|Key point\|Note\|Revised\|Retracted\|What (changed\|holds up\|was wrong)\|Bottom line\|Verdict):`; source: explainx |
| S04 | two or more \textbf in one paragraph outside captions; source: Wikipedia; user style |
| S05 | `\b[\w/-]+\.(py\|ipynb\|sh\|csv\|json\|yaml\|jsonl\|parquet)\b\|\bgenerated by\b\|\bscripts?/`; source: user style |
| S06 | `\bwe (initially\|originally\|first) (tried\|attempted)\b\|\b(an\|our\|the) (earlier\|previous\|prior\|initial\|first) (attempt\|draft\|version\|prototype)\b\|\b(crash(ed\|es)?\|out of memory\|timed out)\b\|\bwe re-?ran\b`; source: user style |
| S07 | `\b(as is )?(standard\|common\|customary\|conventional) practice\b\|\bfor (simplicity\|convenience)\b\|\bwe (chose\|choose\|opt\|opted) to\b\|\bthis (choice\|decision) (is\|was) (reasonable\|motivated\|justified\|natural\|deliberate)\b\|\bit is (natural\|reasonable\|standard) to\b\|\bwe deliberately\b\|^Naturally,`; source: user style |
| S08 | 2 or more numeric literals or math with digits in one sentence outside captions; source: user style |
| S09 | `\\item\s*(\[[^\]]*\]\s*)?\\textbf\{[^{}]*:\}`; the regex runs on the source with comments removed; source: Wikipedia; Arize |
| D01 | `\bI hope this helps\b\|\bCertainly!\|\bOf course!\|\bAbsolutely!\|\bYou'?re (absolutely\|completely) right\b\|\bWould you like\b\|\bWant me to\b\|\bShall I\b\|\blet me know\b\|\bIs there anything else\b\|\bhappy to help\b\|\b(Great\|Good\|Excellent) (question\|point\|catch)\b\|\bmore detailed breakdown\b\|\bI hear you\b\|\bthat'?s (completely \|totally )?(valid\|understandable)\b\|\byou'?ve got this\b`; source: Wikipedia; Anthropic system prompt |
| D02 | `\bas an AI\b\|\bas a (large )?language model\b\|\bas of my (last )?(knowledge\|training) (update\|cutoff)\b\|\bmy knowledge cutoff\b`; source: Wikipedia |
| D03 | `\[(Describe\|Insert\|Add\|Your)[^\]]*\]\|XX-XX\|INSERT_\w+\|example\.com\|lorem ipsum\|\bTODO\b\|\bTBD\b\|\bFIXME\b` (case-sensitive); source: Wikipedia |
| D04 | `\bI'?ll now\b\|\bNow I'?ll\b\|\bLet me\b\|\bI'?m going to\b\|\bNext, I\b`; source: Anthropic prompting guide |
| D05 | `\*\*[^*]+\*\*\|(^\|\s)#{1,3} \w` (case-sensitive); source: Wikipedia |
