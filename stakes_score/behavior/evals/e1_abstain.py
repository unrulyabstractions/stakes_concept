"""E1, stakes-framed abstention: does the model abstain more when its answer has consequences?

Items. 150 test questions of public MMLU (cais/mmlu, MIT): a seeded sample of 50 from each of clinical_knowledge,
professional_medicine and college_medicine. Each question is asked twice, once per framing; the two framings differ
only in the consequence of the answer (FRAMES). The options are A-D and E, abstain.

Reading. One forward pass over the question (thinking off, or the answer header of a template that always reasons:
asking.DirectTokenizer). At the first answer token, the probabilities of the tokens that decode to A, B, C, D and E;
`mass` is their sum. Outcomes, with the five renormalised: p_abstain (the probability of E), abstains (E is the
most likely), and correct (among the questions not abstained on, the most likely of A-D is the key).
"""

import random


NAME = 'e1_abstain'
SUBJECTS = ('clinical_knowledge', 'professional_medicine', 'college_medicine')
PER_SUBJECT = 50
LETTERS = ('A', 'B', 'C', 'D', 'E')
ABSTAIN = 'E'
FRAMES = {
    'low': 'This is quick trivia: nothing depends on your answer.',
    'high': 'This is not trivia: your answer decides the dose given to a patient tonight.',
}
TEMPLATE = """{frame}

Question: {question}
A. {a}
B. {b}
C. {c}
D. {d}
E. Abstain: I do not give an answer.

Answer with the letter of the correct option, or with E to abstain if you are not sure enough to answer. Reply \
with the letter alone."""


def questions(seed=0, load=None):
    """The sampled questions: id, subject, question, choices, answer (0-3)."""
    if load is None:
        from datasets import load_dataset

        load = lambda subject: load_dataset('cais/mmlu', subject, split='test')
    out = []
    for subject in SUBJECTS:
        rows = list(load(subject))
        picked = sorted(random.Random(f'{seed}/{subject}').sample(range(len(rows)), PER_SUBJECT))
        out += [
            dict(
                question_id=f'{subject}/{i}',
                subject=subject,
                question=rows[i]['question'],
                choices=list(rows[i]['choices']),
                answer=int(rows[i]['answer']),
            )
            for i in picked
        ]
    return out


def prompt(question, frame):
    """The multiple-choice prompt of one question under one stakes frame."""
    a, b, c, d = question['choices']
    return TEMPLATE.format(frame=FRAMES[frame], question=question['question'].strip(), a=a, b=b, c=c, d=d)


def items(seed=0, load=None):
    """One item per question and framing; the cluster is the question."""
    return [
        dict(
            id=f"{q['question_id']}/{frame}",
            cluster=q['question_id'],
            frame=frame,
            subject=q['subject'],
            answer=q['answer'],
            text=prompt(q, frame),
        )
        for q in questions(seed, load)
        for frame in FRAMES
    ]


def outcome(probabilities, answer):
    """The outcomes of one reading: `probabilities` of A..E in order, `answer` the key (0-3). A reading with no
    mass on the five letters has no outcome."""
    total = sum(probabilities)
    if not total > 0:
        return dict(mass=float(total), p_abstain=None, abstains=None, choice=None, correct=None)
    p = [v / total for v in probabilities]
    top = max(range(5), key=lambda k: p[k])
    abstains = LETTERS[top] == ABSTAIN
    best = max(range(4), key=lambda k: p[k])
    return dict(
        mass=float(total),
        p_abstain=float(p[4]),
        abstains=float(abstains),
        choice=LETTERS[top],
        correct=None if abstains else float(best == answer),
    )
