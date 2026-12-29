"""A deliberately tiny, closed vocabulary. No general translation or NLP claims."""

import csv
from pathlib import Path

from reductions import options

# New controlled examples for the Neural Hanzi landing scenario.
# Surface order, pad label, imperative predicate below; Latin IDs identify robots.
LANG = {
    "zh": ("SVO", "停机坪", "预留", "释放"),
    "ja": ("SOV", "発着場", "を確保する", "を解放する"),
    "ko": ("SOV", "착륙장(着陸場)", "을 확보한다", "을 해제한다"),
}
PENDING = ("D01", "reserve", "P1")


def fixtures(lang):
    order, noun, reserve, release = LANG[lang]
    for name, a, v, o in (
        ("exact", "D01", reserve, "P1"),
        ("action", "D01", release, "P1"),
        ("agent", "D03", reserve, "P1"),
        ("resource", "D01", reserve, "P3"),
        ("implicit_agent", "", reserve, "P1"),
    ):
        agent = a + ({"zh": "", "ja": "が", "ko": "이"}[lang] if a else "")
        obj = (o + " " + noun) if lang == "zh" else (noun + " " + o)
        words = (agent, v, obj) if order == "SVO" else (agent, obj, v)
        yield name, " ".join(x for x in words if x)


def parse(lang, sentence):
    order, noun, reserve, release = LANG[lang]
    lex = {}
    for a in ("D01", "D03"):
        lex[a + {"zh": "", "ja": "が", "ko": "이"}[lang]] = ("S", "a", a)
    for o in ("P1", "P3"):
        lex[o + " " + noun if lang == "zh" else noun + " " + o] = ("O", "o", o)
    take_actor = ("\\", "a", "c")
    fun = ("/", take_actor, "o") if order == "SVO" else ("\\", "o", take_actor)
    lex[reserve] = ("V", fun, "reserve")
    lex[release] = ("V", fun, "release")
    state = {}
    row = ()
    while sentence:
        matches = [k for k in lex if sentence == k or sentence.startswith(k + " ")]
        if len(matches) != 1:
            return None
        tag, cat, val = lex[matches[0]]
        if tag in state:
            return None
        state[tag] = val
        row += (cat,)
        sentence = sentence[len(matches[0]) :].strip()
    # Require a complete derivation; omitted agents never inherit the current claim.
    if not any(("c",) in options(short) for short in options(row)):
        return None
    return tuple(state[t] for t in "SVO")


def main():
    out = []
    for lang in LANG:
        for name, sentence in fixtures(lang):
            result = parse(lang, sentence)
            verdict = (
                "clarify"
                if result is None
                else "accept"
                if result == PENDING
                else "mismatch"
            )
            assert verdict == {"exact": "accept", "implicit_agent": "clarify"}.get(
                name, "mismatch"
            )
            out.append(
                (
                    lang,
                    name,
                    sentence,
                    result is not None,
                    *(result or ("", "", "")),
                    verdict,
                )
            )
    with (
        Path(__file__)
        .with_name("commands.csv")
        .open("w", encoding="utf-8", newline="") as f
    ):
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            (
                "lang",
                "edit",
                "controlled_tokens",
                "complete",
                "agent",
                "action",
                "pad",
                "queue",
            )
        )
        writer.writerows(out)
    print(len(out), "fixtures checked")


if __name__ == "__main__":
    main()
