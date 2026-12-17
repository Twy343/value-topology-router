"""GSM8K numeric answer parsing; reference access belongs only to offline analysis."""
from collections import Counter
from decimal import Decimal, InvalidOperation
from fractions import Fraction
import re
import unicodedata


def normalize_question(text):
    return ''.join(c for c in unicodedata.normalize('NFKC',text).casefold() if c.isalnum())


def number(text):
    text=text.strip().replace(',', '').replace('$','').replace('−','-')
    text=re.sub(r'\\(?:d?frac)\{(-?[\d.]+)\}\{(-?[\d.]+)\}', r'\1/\2', text)
    if not re.fullmatch(r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:/[+-]?\d+(?:\.\d*)?)?',text):
        return None
    try:
        if '/' in text:
            a,b=text.split('/')
            value=Fraction(Decimal(a))/Fraction(Decimal(b))
        else:
            value=Fraction(Decimal(text))
        return str(value)
    except (ValueError,ZeroDivisionError,InvalidOperation):
        return None


def parse_answer(text):
    markers=re.findall(r'(?:FINAL\s*:|####)\s*([^\n]+)',text,flags=re.I)
    if markers:
        candidate=markers[-1].strip().strip('`').strip()
        if candidate.endswith('.'):
            candidate=candidate[:-1]
        return number(candidate)
    # Simple numeric boxed output, including one level of fraction braces.
    boxes=re.findall(r'\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}',text)
    return number(boxes[-1]) if boxes else None


def vote(candidates):
    answers=[parse_answer(c) for c in candidates]
    valid=[a for a in answers if a is not None]
    if not valid:
        return None
    counts=Counter(valid)
    # Stable earliest-candidate tie break; every strategy uses the same rule.
    return max(valid,key=lambda a:counts[a])


def correct(answer, reference):
    return answer is not None and answer == number(reference)
