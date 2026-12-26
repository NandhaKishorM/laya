#!/usr/bin/env python3
"""Generate the parity fixtures `laya-java` asserts against, by running the real `laya`.

Nothing in `laya-java` may hand-write an expectation that this script can produce. A port's
tokenizer, its sequence budgets and its decode arithmetic all drift silently, and a hand-typed
expectation drifts with them; a generated one cannot. `sdk/typescript/scripts/sync_presets.py`
sets the same precedent for the TypeScript client's presets, including the `--check` gate CI runs.

    gen_fixtures.py             # write laya-java/fixtures/*.json
    gen_fixtures.py --check     # exit 1 if any committed fixture would change

`--check` is what CI runs: it regenerates into memory and diffs, so a change to `laya/` that moves
the contract fails the Java build instead of being discovered by a user.

Phase 0 families (no model weights needed -- these are the tables and the text the model is shown):

  lang_tables.json    every table `laya/lang.py` routes on, and every threshold constant
  presets.json        the preset question dicts, verbatim, as the model receives them
"""
import argparse
import json
import os
import re
import sys
import threading
import unicodedata

HERE = os.path.dirname(os.path.abspath(__file__))
# Where the checkpoint-backed families look for weights when LAYA_FIXTURE_CHECKPOINTS is unset.
# Repo-relative on purpose: this was one developer's absolute home directory, which made WHETHER
# a family regenerates at all a property of whose machine ran the script -- and wrote that path
# into a committed skip marker in an open-source repository.
DEFAULT_CHECKPOINT_ROOT = os.path.normpath(
    os.path.join(HERE, "..", ".work", "checkpoints"))
FIXTURES = os.path.normpath(os.path.join(HERE, "..", "fixtures"))
REPO = os.path.normpath(os.path.join(HERE, "..", ".."))
if REPO not in sys.path:
    sys.path.insert(0, REPO)


def _sorted_set(values):
    """A set as a sorted list: a fixture has to be byte-stable across runs and interpreters."""
    return sorted(values)


def lang_tables():
    """Every table and threshold `laya.lang` decides a route with.

    Read from the imported module, never parsed out of the source: `_SHARED_WORDS`,
    `_EN_ONLY_WORDS` and `_EN_COLLISION_WORDS` are *derived* at import time from `_STOP`, so
    parsing the file would miss the derivation and a port built from it would be subtly wrong.
    """
    from laya import lang

    return {
        "script_ranges": [
            # (name, [(lo, hi), ...]) with the bounds as ints -- a port needs the numbers, not
            # whatever repr the host language gives a range object.
            {"name": name, "ranges": [[int(lo), int(hi)] for lo, hi in ranges]}
            for name, ranges in lang._SCRIPT_RANGES
        ],
        # Sorted so the committed file diffs stably -- but sorting LOSES the declaration order,
        # and that order is data: the language that wins a tied score is the first one iterated.
        # So it is recorded separately rather than inferred from this mapping, which is exactly
        # the mistake `render`'s missing `sort_keys` was already fixed for once.
        "stop_word_order": list(lang._STOP.keys()),
        "stop_words": {code: _sorted_set(words) for code, words in sorted(lang._STOP.items())},
        "short_swedish_words": _sorted_set(lang._SHORT_SWEDISH_WORDS),
        "non_en_diacritics": _sorted_set(lang._NON_EN_DIACRITICS),
        "shared_words": _sorted_set(lang._SHARED_WORDS),
        "nordic_overlap_words": _sorted_set(lang._NORDIC_OVERLAP_WORDS),
        "en_only_words": _sorted_set(lang._EN_ONLY_WORDS),
        "en_collision_words": _sorted_set(lang._EN_COLLISION_WORDS),
        "thresholds": {
            name: getattr(lang, name)
            for name in sorted(n for n in dir(lang)
                               if n.isupper() and isinstance(getattr(lang, n), (int, float))
                               and not isinstance(getattr(lang, n), bool))
        },
        "regexes": {
            # The PATTERN TEXT, not a compiled object: a port must translate these deliberately
            # (Python `\w` under `re.UNICODE` is not JavaScript's `\w`, and neither is Java's).
            name: getattr(lang, name).pattern
            for name in ("_WORD", "_IDENTIFIER", "_CODE_LINE", "_JOINED", "_LETTER_RUN")
            if hasattr(lang, name) and hasattr(getattr(lang, name), "pattern")
        },
    }


def _state_repr(state):
    """A state as JSON, with `bytes` tagged so a port can rebuild the exact leaf."""
    if isinstance(state, (bytes, bytearray)):
        return {"kind": "bytes", "value": list(state)}
    if isinstance(state, str):
        return {"kind": "string", "value": state}
    return {"kind": "json", "value": state}


def _unicode_digests():
    """One sha256 per character property, over every code point.

    A digest rather than a table: the committed Java tables already hold the ranges, and what
    needs proving is that they still agree with CPython over the WHOLE of Unicode and not just
    over the corpus below. Eleven hashes do that in 700 bytes of fixture, and they fail the moment
    a JDK upgrade, a table edit or a CPython bump moves a single code point.

    Surrogates are included for the predicates -- Python reports every one of them false, and so
    must a port -- and excluded from the lowercase digest, which no port can represent.
    """
    import hashlib

    word = re.compile(r"[^\W\d_]", re.UNICODE)
    digit = re.compile(r"\d", re.UNICODE)
    predicates = {
        "alpha": lambda ch: ch.isalpha(),
        "word": lambda ch: word.fullmatch(ch) is not None,
        "combining": lambda ch: unicodedata.combining(ch) != 0,
        "digit": lambda ch: digit.fullmatch(ch) is not None,
        "upper": lambda ch: ch.isupper(),
        "lower": lambda ch: ch.islower(),
        "space": lambda ch: ch.isspace(),
        # `laya.email`'s two. `mark` is the Mn/Mc/Me categories, which the `combining` digest
        # above does NOT cover: that is the canonical combining class, and the two disagree on
        # 1,528 code points. `initial` is Lu/Lt/Lo, which `upper` does not cover either --
        # `str.isupper()` is the Uppercase property, and the two sets are not nested in either
        # direction.
        "mark": lambda ch: unicodedata.category(ch).startswith("M"),
        "initial": lambda ch: unicodedata.category(ch) in ("Lu", "Lt", "Lo"),
        # CPython's `_PyUnicode_IsCased` and `_PyUnicode_IsCaseIgnorable`, which drive
        # `handle_capital_sigma` in `Objects/unicodeobject.c`.
        "cased": lambda ch: ch.isupper() or ch.islower() or unicodedata.category(ch) == "Lt",
        "case_ignorable": lambda ch: (
            not (0xD800 <= ord(ch) <= 0xDFFF)
            and (ch + "\u03A3").lower()[-1] != "\u03C2"
            and ("\u0391" + ch + "\u03A3").lower()[-1] == "\u03C2"
        ),
    }
    out = {}
    for name, predicate in predicates.items():
        digest = hashlib.sha256()
        for cp in range(0x110000):
            digest.update(b"1" if predicate(chr(cp)) else b"0")
        out[name] = digest.hexdigest()

    lower = hashlib.sha256()
    sigma_before = hashlib.sha256()
    sigma_between = hashlib.sha256()
    sigma_after = hashlib.sha256()
    for cp in range(0x110000):
        if 0xD800 <= cp <= 0xDFFF:
            continue
        ch = chr(cp)
        mapped = ",".join(str(ord(c)) for c in ch.lower())
        lower.update(("%d:%s;" % (cp, mapped)).encode("ascii"))
        sigma_before.update(b"1" if (ch + "\u03A3").lower()[-1] == "\u03C2" else b"0")
        sigma_between.update(b"1" if ("\u0391" + ch + "\u03A3").lower()[-1] == "\u03C2" else b"0")
        sigma_after.update(b"1" if ("\u0391\u03A3" + ch).lower()[1] == "\u03C2" else b"0")
    out["python_lower"] = lower.hexdigest()
    out["final_sigma_before"] = sigma_before.hexdigest()
    out["final_sigma_between"] = sigma_between.hexdigest()
    out["final_sigma_after"] = sigma_after.hexdigest()

    from laya import lang

    script = hashlib.sha256()
    for cp in range(0x110000):
        script.update(((lang._script_of(chr(cp)) or "") + ";").encode("ascii"))
    out["script_of"] = script.hexdigest()
    return out


def _round_to_int_cases():
    """Python's one-argument `round` on halfway values, and on the products `_analyse_text` forms.

    Pinned at the function level and not through the corpus, because the rounding MODE is
    currently UNOBSERVABLE through `analyse`: the rounded value only ever feeds
    `n_non_latin >= NON_LATIN_MIN_LETTERS`, half-to-even and half-up differ only at an exact
    k + 0.5 with k even, and at an EVEN threshold both land on the same side of it. It becomes
    observable the moment that threshold is odd -- at 9, a product of 8.5 is 8 half-to-even and 9
    half-up. A mutant that swapped the mode survived all of the corpus, so the contract is
    recorded here instead of being left to a coincidence in a table.
    """
    values = [k + 0.5 for k in range(0, 24)]
    values += [-(k + 0.5) for k in range(0, 5)]
    values += [0.0, 1.0, 9.0, 10.0, 0.49999999999999994, 9.499999999999998, 10.000000000000002]
    for fraction in (0.1, 0.1234, 0.2, 0.25, 0.3333, 0.5, 0.75, 0.9999, 0.0312):
        for letters in (0, 1, 9, 10, 17, 20, 33, 40, 85, 100, 4000):
            values.append(round(fraction, 4) * letters)
    out, seen = [], set()
    for value in values:
        key = repr(value)
        if key in seen:
            continue
        seen.add(key)
        out.append([value, round(value)])
    return out


def lang_detect():
    """Every output `laya.lang` produces, over a corpus built to break a port.

    WHY EACH CASE IS HERE. The corpus is not a sample of real traffic; every entry exercises a
    branch that a reimplementation gets wrong by default:

      * the four regexes, which no other language spells the same way -- Java's `\\w` admits
        combining marks that Python's does not, and `String.split` drops trailing empty fields
        where Python's keeps them;
      * `str.lower()`, which follows CPython's Unicode version and Final_Sigma context rule and is
        not one-to-one (U+0130);
      * `str.isspace()`, which `Character.isWhitespace` disagrees with on four code points, two of
        them the no-break spaces a pasted ticket is full of;
      * `round(x, 4)` and `round(x)`, both of which are half-to-EVEN on the exact binary value;
      * dict insertion order, which decides the script profile's order and every tie between two
        languages with the same score;
      * and the structured-state scans, where a long English stack trace must not outvote a short
        foreign message, and a name field must not pull an English ticket off the English model.

    Each case records the full output of `state_text`, `detect_script`, `script_profile`,
    `latin_profile`, `analyse` and `is_english`. String cases also record every internal helper,
    so a failure names the step that broke rather than only the verdict.
    """
    from laya import lang

    long_english = ("The customer reports that the dashboard will not load after the update. "
                    "We have asked for a screenshot and the browser console output. ") * 40
    cases = [
        ("empty", ""),
        ("whitespace-only", "   \t\n  "),
        ("nbsp-only", "\u00a0\u00a0"),
        ("plain-english", "I cannot log in to my account and the password reset email never arrives."),
        ("english-short", "reset password"),
        ("english-one-word", "refund"),
        ("english-three-words", "please reset this"),
        ("english-with-cafe", "We met at the cafe near the office and the invoice was paid."),
        ("english-with-accented-loanword", "We met at the caf\u00e9 near the office and the invoice was paid."),
        ("english-with-three-accents", "The caf\u00e9 r\u00e9sum\u00e9 of Jos\u00e9 was attached to the ticket."),
        ("english-rescue-two-en-only-words", "Please the invoice caf\u00e9 and we will have it."),
        ("french", "Je ne peux pas me connecter a mon compte et le mot de passe ne fonctionne pas."),
        ("french-accented", "Je n'arrive pas \u00e0 me connecter \u00e0 mon compte, le mot de passe est refus\u00e9."),
        ("spanish", "No puedo iniciar sesion en mi cuenta y la contrasena no funciona para nada."),
        ("spanish-accented", "No puedo iniciar sesi\u00f3n en mi cuenta y la contrase\u00f1a no funciona."),
        ("portuguese-stripped", "Voce pode me mandar a nota fiscal do pedido que eu fiz ontem?"),
        ("portuguese-accented", "Voc\u00ea pode me mandar a nota fiscal do pedido que eu fiz ontem?"),
        ("portuguese-jargon-english", "Deu erro 500 no endpoint de login depois do update de ontem"),
        ("italian", "Non riesco ad accedere al mio account e la password non funziona piu"),
        ("italian-articulated", "Ho ricevuto la fattura nel mese di marzo ma non trovo il pagamento"),
        ("german", "Ich kann mich nicht in mein Konto einloggen und das Passwort wird nicht akzeptiert."),
        ("german-der-twice", "reduzieren der helligkeit der lichter"),
        ("dutch", "Het is niet mogelijk om in te loggen op mijn account met dit wachtwoord"),
        ("swedish", "Jag kan inte logga in pa mitt konto och jag behover hjalp med losenord"),
        ("swedish-login-phrase", "kan inte logga in"),
        ("swedish-short-fragment", "glomt losenord"),
        ("swedish-one-short-word", "losenord"),
        ("danish-nordic-overlap", "Hej jeg kan ikke komme ind pa min konto"),
        ("romanian", "Nu pot sa intru in contul meu si parola nu functioneaza pentru care am"),
        ("romanian-diacritics", "Nu pot s\u0103 intru \u00een contul meu \u0219i parola nu func\u021bioneaz\u0103"),
        ("banglish", "ami amar account e login korte parchi na, password ta kaj korche na"),
        ("azerbaijani", "M\u0259n hesabima daxil ola bilmir\u0259m v\u0259 \u015fifr\u0259 i\u015fl\u0259mir, bu \u00fc\u00e7\u00fcn k\u00f6m\u0259k"),
        ("polish-no-stoplist", "Nie mog\u0119 si\u0119 zalogowa\u0107 na swoje konto, has\u0142o nie dzia\u0142a"),
        ("turkish-no-stoplist", "Hesab\u0131ma giri\u015f yapam\u0131yorum ve \u015fifre \u00e7al\u0131\u015fm\u0131yor, yard\u0131m"),
        ("turkish-dotted-capital-I", "\u0130stanbul \u0130zmir \u0130ngilizce"),
        ("shared-words-only", "la o un de pe ca e que"),
        ("hindi", "\u092e\u0948\u0902 \u0905\u092a\u0928\u0947 \u0916\u093e\u0924\u0947 \u092e\u0947\u0902 \u0932\u0949\u0917 \u0907\u0928 \u0928\u0939\u0940\u0902 \u0915\u0930 \u092a\u093e \u0930\u0939\u093e \u0939\u0942\u0902"),
        ("korean", "\uacc4\uc815\uc5d0 \ub85c\uadf8\uc778\ud560 \uc218 \uc5c6\uc5b4\uc694"),
        ("japanese", "\u30a2\u30ab\u30a6\u30f3\u30c8\u306b\u30ed\u30b0\u30a4\u30f3\u3067\u304d\u307e\u305b\u3093"),
        ("chinese", "\u6211\u65e0\u6cd5\u767b\u5f55\u6211\u7684\u8d26\u6237"),
        ("arabic", "\u0644\u0627 \u0623\u0633\u062a\u0637\u064a\u0639 \u062a\u0633\u062c\u064a\u0644 \u0627\u0644\u062f\u062e\u0648\u0644"),
        ("hebrew", "\u05d0\u05e0\u05d9 \u05dc\u05d0 \u05d9\u05db\u05d5\u05dc \u05dc\u05d4\u05ea\u05d7\u05d1\u05e8"),
        ("greek", "\u0394\u03b5\u03bd \u03bc\u03c0\u03bf\u03c1\u03ce \u03bd\u03b1 \u03c3\u03c5\u03bd\u03b4\u03b5\u03b8\u03ce"),
        ("cyrillic", "\u042f \u043d\u0435 \u043c\u043e\u0433\u0443 \u0432\u043e\u0439\u0442\u0438 \u0432 \u0441\u0432\u043e\u0439 \u0430\u043a\u043a\u0430\u0443\u043d\u0442"),
        ("thai", "\u0e09\u0e31\u0e19\u0e40\u0e02\u0e49\u0e32\u0e2a\u0e39\u0e48\u0e23\u0e30\u0e1a\u0e1a\u0e44\u0e21\u0e48\u0e44\u0e14\u0e49"),
        ("tamil", "\u0b8e\u0ba9\u0bcd \u0b95\u0ba3\u0b95\u0bcd\u0b95\u0bbf\u0bb2\u0bcd \u0b89\u0bb3\u0bcd\u0ba8\u0bc1\u0bb4\u0bc8\u0ba3 \u0bae\u0bc1\u0b9f\u0bbf\u0baf\u0bb5\u0bbf\u0bb2\u0bcd\u0bb2\u0bc8"),
        ("amharic", "\u12a0\u1230\u120b\u121d \u12a8\u1218\u1308\u1263\u1275 \u12a0\u120d\u127d\u120d\u121d"),
        ("georgian", "\u10d5\u10d4\u10e0 \u10d5\u10d0\u10ee\u10d4\u10e0\u10ee\u10d4 \u10d0\u10dc\u10d2\u10d0\u10e0\u10d8\u10e8\u10d8"),
        ("armenian", "\u0535\u057d \u0579\u0565\u0574 \u056f\u0561\u0580\u0578\u0572\u0561\u0576\u0578\u0582\u0574 \u0574\u057f\u0576\u0565\u056c"),
        ("unlisted-script-kawi", "\U00011f00\U00011f01\U00011f02\U00011f03\U00011f04"),
        ("cjk-extension-b", "\U00020000\U00020001\U00020002"),
        ("fullwidth-latin", "\uff28\uff45\uff4c\uff4c\uff4f \uff37\uff4f\uff52\uff4c\uff44"),
        ("latin-ext-additional", "\u1e9e\u1ebd\u1ec5\u1e0d\u1e25"),
        ("ipa-pronunciation", "The name is pronounced [vl\u0250\u02c8d\u02b2im\u02b2\u0268r] in Russian and that is all"),
        ("greek-symbol-in-english", "Set \u03b1 to 0.05 and then re-run the whole evaluation again"),
        ("cyrillic-proper-name", "The reviewer was \u0414\u043c\u0438\u0442\u0440\u0438\u0439 \u041f\u0435\u0442\u0440\u043e\u0432\u0438\u0447 and he approved the change"),
        ("cyrillic-name-with-combining", "The reviewer was \u0412\u043b\u0430\u0434\u0438\u0301\u043c\u0438\u0440 and he approved the change"),
        ("latin-brand-in-cjk", "ACME-ORDER-99281-XYZ \u6ce8\u6587\u304c\u5c4a\u304d\u307e\u305b\u3093"),
        ("latin-plurality-over-cjk", "Order ACME-99281 shipped but the label is wrong \u6ce8\u6587\u756a\u53f7\u304c\u9055\u3044\u307e\u3059\u3088"),
        ("urls-and-emails", "See github.com/acme/repo and mail user@acme.com about v1.2.3 in the U.S.A."),
        ("url-heavy-portuguese-looking", "github.com e os.path com o.com de.com na.com"),
        ("leading-dot-identifier", ".com .org .net and the rest of the list is here now"),
        ("at-after-dot", "a.@b and the rest of this sentence is plain English prose here"),
        ("sentence-final-period", "Il pacco e arrivato. Non trovo la fattura nel portale adesso."),
        ("code-line", "result = round(el, 2); os.path.join(a, b)"),
        ("acronym-heavy-english", "The MON LA EST COM DES game was moved to the next week entirely"),
        ("all-caps-portuguese", "N\u00c3O CONSIGO ENTRAR NA MINHA CONTA E A SENHA N\u00c3O FUNCIONA"),
        ("joined-compound-names", "Nav/Com and OS/2 and C:\\DOS\\mode were all on the same list"),
        ("nbsp-joined-words", "Je\u00a0ne\u00a0peux\u00a0pas\u00a0me\u00a0connecter\u00a0a\u00a0mon\u00a0compte\u00a0du\u00a0tout"),
        ("final-sigma", "\u0394\u0395\u039d \u039c\u03a0\u039f\u03a1\u03a9 \u039d\u0391 \u03a3\u03a5\u039d\u0394\u0395\u0398\u03a9"),
        ("final-sigma-word-end", "\u039f\u0394\u039f\u03a3 \u03a3\u03a5\u039d\u0394\u0395\u03a3\u0397\u03a3"),
        ("english-with-portuguese-line",
         "Customer ticket #4471\nNao consigo entrar na minha conta e a senha nao funciona\nAgent: asked for a screenshot"),
        ("english-stack-trace-with-german-line",
         "Traceback (most recent call last):\n  File \"app.py\", line 12, in handler\n    raise ValueError(x)\nIch kann mich nicht in mein Konto einloggen und das Passwort geht nicht"),
        ("single-line-english-only", "I cannot log in to my account at all today"),
        ("short-lines-under-seven", "ok\nno\nyes\nfail\nabcdef"),
        # Each of the six below exists because a mutant survived without it. They are not extra
        # samples of traffic; each one is the single discriminating input for one decision.
        #
        # 32 letters of which one is Greek: a non-Latin share of exactly 1/32 = 0.03125, which at
        # four decimals is a halfway case. Python's round gives 0.0312 and the
        # `Math.round(x * 1e4) / 1e4` spelling laya-ts uses gives 0.0313.
        ("one-greek-letter-in-thirty-two", "Set the threshold values to \u0391 and rerun"),
        # The same halfway case on the other rounded field: one diacritic in exactly 32 characters.
        ("one-diacritic-in-thirty-two", "caf\u00e9 " + "x" * 27),
        # Four scripts in the profile, so its ORDER is observable. With fewer than two non-Latin
        # keys an unordered map passes, which is how a HashMap here survived.
        ("three-non-latin-scripts", "\u0391\u0392 \u0411\u0412 \u6f22\u5b57 and some latin words here"),
        # Three Latin letters against three Greek ones. The counts tie, and the tie-break is that
        # Latin is inserted LAST, so the named script wins -- which only holds while the mapping
        # keeps insertion order.
        ("latin-and-greek-tied", "abc \u0391\u0392\u0393"),
        # `todo` is an English word as well as a Spanish one, so it counts once however often it
        # repeats. Counting both occurrences scores Spanish 2, clears the margin, and sends this
        # to the multilingual checkpoint; counting it once scores 1 and leaves it undecided.
        ("collision-word-twice", "todo todo bueno bueno"),
        # German scores 2 against English's 1, which is a margin of exactly one. The reference
        # requires two, so this is English; a margin of one would call it German.
        ("margin-exactly-one-over-english", "der nicht the house"),
        # The branch carrying the sharpest comment in the reference: English wins the whole-text
        # read, so the line-by-line scan runs, and one line alone names a foreign language. These
        # are the only cases that can produce a `mixed_segment`, and they are plain strings on
        # purpose -- a string skips the per-leaf scan, so the segment scan is the only thing that
        # can set it and a port that skipped the scan entirely would still fail here.
        ("english-note-with-portuguese-line",
         "The customer opened this ticket yesterday and we have asked for a screenshot.\n"
         "The browser console shows no errors and the network tab looks clean to me.\n"
         "Nao consigo entrar na minha conta e a senha nao funciona de jeito nenhum\n"
         "We will escalate this to the platform team if it is not resolved today."),
        ("portuguese-line-first-then-english",
         "Nao consigo entrar na minha conta e a senha nao funciona de jeito nenhum\n"
         "The customer opened this ticket yesterday and we have asked for a screenshot.\n"
         "The browser console shows no errors and the network tab looks clean to me.\n"
         "We will escalate this to the platform team if it is not resolved today."),
        ("english-note-with-german-line",
         "The customer opened this ticket yesterday and we have asked for a screenshot.\n"
         "The browser console shows no errors and the network tab looks clean to me.\n"
         "Ich kann mich nicht in mein Konto einloggen und das Passwort wird nicht akzeptiert\n"
         "We will escalate this to the platform team if it is not resolved today."),
        ("english-note-with-code-line-and-foreign-line",
         "The customer opened this ticket yesterday and we have asked for a screenshot.\n"
         "result = round(el, 2); os.path.join(a, b)\n"
         "Non riesco ad accedere al mio account nel portale e la fattura non arriva\n"
         "We will escalate this to the platform team if it is not resolved today."),
        ("english-note-with-acronym-line-and-foreign-line",
         "The customer opened this ticket yesterday and we have asked for a screenshot.\n"
         "MON LA EST COM DES\n"
         "Nao consigo entrar na minha conta e a senha nao funciona de jeito nenhum\n"
         "We will escalate this to the platform team if it is not resolved today."),
    ]
    structured = [
        ("none-state", None),
        ("number-state", 42),
        ("bool-state", True),
        ("empty-dict", {}),
        ("empty-list", []),
        ("bytes-valid", "N\u00e3o consigo entrar na minha conta e a senha n\u00e3o funciona".encode("utf-8")),
        ("bytes-invalid", b"\xff\xfe not utf-8 at all"),
        ("dict-english-note-and-portuguese-message", {
            "note": long_english,
            "message": "Nao consigo entrar na minha conta e a senha nao funciona de jeito nenhum",
        }),
        ("dict-portuguese-past-the-cap", {
            "note": long_english,
            "tail": "Nao consigo entrar na minha conta e a senha nao funciona de jeito nenhum",
        }),
        ("dict-english-name-field", {"name": "Jos\u00e9", "body": "Please reset my password for this account today"}),
        ("dict-cyrillic-name-field", {"name": "\u0414\u043c\u0438\u0442\u0440\u0438\u0439", "body": "Please reset my password for this account today"}),
        ("dict-all-english", {"a": "Please reset my password", "b": "The dashboard will not load at all"}),
        ("nested-list-of-dicts", [{"t": "Please reset my password for the account"},
                                  {"t": "Ich kann mich nicht in mein Konto einloggen und das Passwort"}]),
        ("deep-nesting-within-limit", [[[[[["Ich kann mich nicht in mein Konto einloggen und das Passwort"]]]]]]),
        ("deep-nesting-past-limit", [[[[[[["Ich kann mich nicht in mein Konto einloggen und das Passwort"]]]]]]]),
        ("dict-with-korean-value", {"id": "ORDER-1", "msg": "\uacc4\uc815\uc5d0 \ub85c\uadf8\uc778\ud560 \uc218 \uc5c6\uc5b4\uc694 \ub3c4\uc640\uc8fc\uc138\uc694"}),
        ("dict-with-code-leaf", {"trace": "result = round(el, 2);\nos.path.join(a, b)",
                                 "msg": "Please take a look at this when you can"}),
        ("list-of-numbers", [1, 2.5, None, True]),
        ("long-single-leaf-over-budget", long_english),
        ("two-leaves-budget-split", ["x" * 3990, "Nao consigo entrar na minha conta e a senha nao funciona"]),
        # A short English note leaves the segment scan enough budget to reach the second field, so
        # here the segment scan names the language and records the field. Its sibling above, whose
        # note is long enough to exhaust the budget, is answered by the per-leaf scan instead and
        # records no segment -- the two together pin both halves of #384.
        ("dict-short-english-note-and-german-message", {
            "note": ("The customer opened this ticket yesterday and we have asked for a "
                     "screenshot. The browser console shows no errors and the network tab "
                     "looks clean to me. We will escalate this to the platform team today. "),
            "message": "Ich kann mich nicht in mein Konto einloggen und das Passwort geht nicht",
        }),
    ]

    def record(name, state):
        text = lang.state_text(state)
        profile = lang.latin_profile(text)
        analysis = lang.analyse(state)
        row = {
            "name": name,
            "state": _state_repr(state),
            "state_text": text,
            "detect_script": lang.detect_script(text),
            "script_profile": lang.script_profile(text),
            "latin_profile": {
                "language": profile["language"],
                "english_hits": profile["english_hits"],
                "diacritic_rate": profile["diacritic_rate"],
                "looks_non_english": profile["looks_non_english"],
            },
            "analyse": {
                "script": analysis["script"],
                "script_profile": analysis["script_profile"],
                "language": analysis["language"],
                "is_english": analysis["is_english"],
                "language_undecided": analysis["language_undecided"],
                "diacritic_rate": analysis["diacritic_rate"],
                "non_latin_fraction": analysis["non_latin_fraction"],
                "mixed_segment": analysis["mixed_segment"],
            },
            "is_english": lang.is_english(state),
        }
        if isinstance(state, str):
            blanked = lang._LETTER_RUN.sub(
                lambda m: " " if m.group().isupper() else m.group(), state)
            row["helpers"] = {
                "words": lang._WORD.findall(state),
                "substitute_identifiers": lang._IDENTIFIER.sub(" ", state),
                "non_latin_words": lang._non_latin_words(state),
                "named_prose_language": lang._named_prose_language(state),
                "has_code_line": bool(lang._CODE_LINE.search(state)),
                "has_joined_tokens": [bool(lang._JOINED.search(tok)) for tok in state.split()],
                "blank_upper_runs": blanked,
                "python_lower": state.lower(),
                "strip": state.strip(),
                "split_whitespace": state.split(),
                "split_newline": state.split("\n"),
                "count_alpha": sum(ch.isalpha() for ch in state),
                "code_point_length": len(state),
                "english_rescued_by_words": lang._english_rescued_by_words(
                    lang._WORD.findall(lang._IDENTIFIER.sub(" ", state).replace("\u0130", "i").lower()),
                    profile["diacritic_rate"]),
            }
        return row

    final_sigma = [
        {"name": name, "input": text, "expected": text.lower()}
        for name, text in (
            ("odos", "\u039f\u0394\u039f\u03a3"),
            ("bare-sigma", "\u03a3"),
            ("dot-sigma", ".\u03a3"),
            ("word-final-before-space", "\u0391\u03a3 \u0392"),
            ("medial-sigma", "\u0391\u03a3\u0391"),
            ("final-before-dot", "\u0391\u03a3."),
            ("combining-acute-before", "\u0391\u0301\u03a3"),
            ("combining-acute-after", "\u0391\u03a3\u0301"),
            ("combining-acute-between", "\u0391\u03a3\u0301\u0392"),
            ("double-sigma-after-alpha", "\u0391\u03a3\u03a3"),
            ("initial-sigma", "\u03a3\u0391"),
            ("non-greek-cased-before", "A\u03a3"),
            ("supplementary-cased-before", "\U00010400\u03a3"),
            ("supplementary-cased-after", "\u0391\u03a3\U00010400"),
            ("apostrophe-before", "\u0391'\u03a3"),
            ("middle-dot-before", "\u0391\u00b7\u03a3"),
            ("right-single-quote-before", "\u0391\u2019\u03a3"),
            ("apostrophe-only-before", "'\u03a3"),
            ("apostrophe-between", "\u0391\u03a3'\u0392"),
            ("middle-dot-between", "\u0391\u03a3\u00b7\u0392"),
            ("right-single-quote-between", "\u0391\u03a3\u2019\u0392"),
            ("cased-and-case-ignorable-before", "\u02b0\u03a3"),
            ("dotted-capital-I-before", "\u0130\u03a3"),
            ("dotted-capital-I-after", "\u0391\u03a3\u0130"),
        )
    ]

    return {
        "thresholds": {
            "non_en_diacritic_rate": lang.NON_EN_DIACRITIC_RATE,
            "english_rescue_diacritic_rate": lang.ENGLISH_RESCUE_DIACRITIC_RATE,
            "non_latin_fraction": lang.NON_LATIN_FRACTION,
            "non_latin_min_fraction": lang.NON_LATIN_MIN_FRACTION,
            "non_latin_min_letters": lang.NON_LATIN_MIN_LETTERS,
        },
        "unicode_version": unicodedata.unidata_version,
        "unicode_digests": _unicode_digests(),
        "round_to_int": _round_to_int_cases(),
        "final_sigma": final_sigma,
        "cases": [record(name, state) for name, state in cases]
                 + [record(name, state) for name, state in structured],
    }

def presets():
    """The preset question dicts exactly as a caller receives them, and as the model is shown them.

    `laya.presets` builds these; one changed word is a different question and therefore a
    different answer, so a port must generate them rather than retype them.
    """
    from laya import presets as mod

    out = {}
    for name in sorted(n for n in dir(mod) if n.endswith("_questions") or n.endswith("Questions")):
        value = getattr(mod, name)
        if callable(value):
            try:
                value = value()
            except TypeError:
                continue
        if isinstance(value, dict):
            out[name] = value

    # `state_field` is the other half of the module and was not recorded: it reads the backtick
    # convention out of each preset's instructions, so a port that retyped one instruction without
    # its backticks would still match the question dicts above and then silently report that the
    # preset names no field. Recorded per preset, plus the inputs that must answer None -- a spec
    # that names nothing, one that names two different fields, and the empty mapping.
    hostile = {
        "no-backticks": {"q": {"type": "noul", "instructions": "Is this urgent?"}},
        "two-fields": {
            "a": {"type": "noul", "instructions": "Does `message` ask for a refund?"},
            "b": {"type": "noul", "instructions": "Is `body` urgent?"},
        },
        "same-field-twice": {
            "a": {"type": "noul", "instructions": "Does `message` ask for a refund?"},
            "b": {"type": "noul", "instructions": "Is `message` urgent?"},
        },
        "empty": {},
        "missing-instructions": {"q": {"type": "noul"}},
        "null-instructions": {"q": {"type": "noul", "instructions": None}},
        "non-word-backticks": {"q": {"type": "noul", "instructions": "Read `a-b` and `c d`."}},
        "underscored-field": {"q": {"type": "noul", "instructions": "Read `customer_message`."}},
        "backtick-in-criteria-only": {
            "q": {"type": "choice", "instructions": "Pick one.",
                  "criteria": {"x": "look at `message`"}},
        },
    }
    out["state_field"] = {name: mod.state_field(spec) for name, spec in out.items()
                          if isinstance(spec, dict)}
    out["state_field_hostile"] = {name: mod.state_field(spec)
                                  for name, spec in hostile.items()}
    out["hostile_specs"] = hostile
    # `email_questions` is the one preset that takes an argument, and a caller's categories must
    # replace the defaults rather than merge with them.
    out["email_questions_custom"] = mod.email_questions(
        {"ops": "incidents and deploys", "legal": "contracts and compliance"})
    out["email_questions_empty_categories"] = mod.email_questions({})
    return out


# A corpus chosen to break a tokenizer port, not to flatter it. Each entry is (id, text); the id
# is the join key between this fixture and the Java test, so it must stay stable.
TOKENIZER_CORPUS = [
    ("empty", ""),
    ("space", " "),
    ("ascii-prose", "We were billed twice for March and want a refund today."),
    ("ascii-punct", "!!! ??? ... --- *** ((())) [[]] {{}} <<>> ~~~ ///"),
    ("digits", "0 1 42 007 3.14159 1,000,000 -17 1e9 0x1F 2026-10-04"),
    ("leading-space", "   leading spaces"),
    ("trailing-space", "trailing spaces   "),
    ("inner-runs", "a  b\t\tc\n\nd\r\ne   f"),
    ("newlines-only", "\n\n\n"),
    ("cjk-zh", "我们三月份被重复收费了两次，请今天退还重复的金额。"),
    ("cjk-ja", "三月に二重請求されました。至急返金してください。"),
    ("cjk-ko", "3월에 두 번 청구되었습니다. 환불해 주세요."),
    ("arabic", "لقد تم محاسبتنا مرتين في شهر مارس، يرجى رد المبلغ المكرر اليوم."),
    ("hebrew", "חויבנו פעמיים במרץ, אנא החזירו את הסכום הכפול."),
    ("devanagari", "मुझसे मार्च में दो बार शुल्क लिया गया, कृपया राशि वापस करें।"),
    ("thai", "เราถูกเรียกเก็บเงินสองครั้งในเดือนมีนาคม"),
    ("cyrillic", "С нас дважды списали оплату в марте, верните деньги."),
    ("greek", "Μας χρέωσαν δύο φορές τον Μάρτιο, θέλουμε επιστροφή."),
    ("mixed-scripts", "Refund 退款 استرداد वापसी now!"),
    # NFC matters: english normalises NFC, multilingual does not. The same grapheme, composed and
    # decomposed, must tokenize the way the real tokenizer says -- not the way a port assumes.
    ("nfc-composed", "caf\u00e9 na\u00efve \u00fcber"),
    ("nfd-decomposed", "cafe\u0301 nai\u0308ve u\u0308ber"),
    ("combining-stack", "a\u0301\u0302\u0303\u0304\u0305"),
    ("emoji", "\U0001f600 \U0001f389 \u2764\ufe0f"),
    ("emoji-zwj", "\U0001f468\u200d\U0001f469\u200d\U0001f466 \U0001f3f3\ufe0f\u200d\U0001f308"),
    ("emoji-skin-tone", "\U0001f44d\U0001f3fd \U0001f64f\U0001f3ff"),
    # U+2581 is the Metaspace replacement itself: a port that substitutes spaces naively will
    # collide with a caller who sent this character on purpose.
    ("metaspace-char", "price\u2581list\u2581here"),
    # Characters absent from the multilingual vocabulary, so `byte_fallback` must fire and emit
    # `<0xNN>` tokens. The curated corpus above contains NOT ONE such character, and a port whose
    # fallback was disabled outright still passed every entry of it while diverging on 25% of a
    # 30,000-string random sweep. The fixture now carries the case the sweep found.
    ("byte-fallback-rare-scripts", "\U00010A00 \u0CF1 \U00016FE0 \U0001E900"),
    ("byte-fallback-in-prose", "refund \U00010A00 now please"),
    ("byte-fallback-adjacent", "\U00010A00\U00010A00\u0CF1"),
    ("zero-width", "a\u200bb\u200cc\u200dd\ufeffe"),
    ("rtl-marks", "a\u202eb\u202cc \u200f\u200e"),
    ("mask-literal-angle", "please <mask> this and <pad> that"),
    ("mask-literal-square", "please [MASK] this and [PAD] that"),
    ("unspaced-long", "a" * 2000),
    ("unspaced-cjk-long", "中" * 1000),
    ("repeated-word", "refund " * 400),
    ("one-char-lines", "\n".join("a" * 500)),
    ("url-ish", "see https://example.com/a/b?c=d&e=f#g and mail to a.b+c@example.co.uk"),
    ("code-ish", "if (x == 1) { return y[0].z(); } // comment"),
    ("tabs-json", '{"a": [1, 2], "b": {"c": null}}'),
]

# Option text long enough that `build_head`'s `max_length=48` truncation at the tokenizer bites.
LONG_OPTION = ("a refund of the duplicate charge together with written confirmation that the "
               "payment method on file has been removed and will not be charged again under any "
               "circumstances whatsoever, including renewals")

# Route cases, each naming the precedence level or detection branch it exercises. `state` is a
# plain string unless noted; `questions` is a bare id -> spec mapping.
_WORKFLOW_IDS = {
    "agent_trace_observability": ["action", "needs_review", "outcome", "risk", "urgency"],
    "customer_service": ["action", "category", "churn_risk", "needs_human", "urgency"],
    "invoice_processing": ["discrepancy_severity", "disposition", "duplicate", "matches_order",
                           "urgency"],
    "security_incidents": ["credential_compromise", "disposition", "severity", "true_positive",
                           "urgency"],
}


def _noul_set(ids):
    """A question mapping with those ids, which is all `match_typed_decisions_workflow` reads."""
    return {qid: {"type": "noul", "instructions": "Is `message` about %s?" % qid} for qid in ids}


def router():
    """Everything `laya.router` decides before a checkpoint is loaded.

    The routing decision is the part of the router that is pure logic, and it is the part that
    decides whether a request reaches a checkpoint that can read it. The English checkpoint does
    not degrade gently off English -- 0.100 on 20-option Hindi intent against 0.050 for random,
    while reporting high confidence -- so a wrong route is a wrong answer delivered confidently.

    The `reason` strings are recorded too, not just the model. They are user-visible, they go into
    API responses, and they are built with two Python formats that Java spells differently:
    `%r`, which is CPython's repr, and `%.0f`, which rounds halves to EVEN where
    `String.format("%.0f", ...)` rounds them up. One of the reasons interpolates the mixed
    segment, a slice of the caller's own text, so both formats see arbitrary input.
    """
    from laya import router as mod

    names = ["english", "multilingual", "typed-decisions"]
    aliases = sorted(mod._ALIASES)
    hostile_names = ["", "  ", "ENGLISH", " english ", "English", "nope", "laya-x", "en-US",
                     "typed decisions", "multilingual2",
                     # Padded with whitespace Python strips and Java's String.trim does NOT:
                     # a no-break space, an ideographic space, a narrow no-break space, NEL.
                     # A config file pasted from a browser, or a CJK input method, produces these.
                     "\u00a0english", "english\u00a0", "\u3000multilingual",
                     "typed-decisions\u202f", "\u0085en"]

    def normalise(name):
        try:
            return {"ok": mod.normalise_name(name)}
        except ValueError as failure:
            return {"error": str(failure)}

    def spec(name):
        resolved = mod.resolve_model_spec(name)
        return None if resolved is None else list(resolved)

    english_codes = [
        None, "", "   ", "en", "EN", "En", "eng", "english", "ENGLISH",
        "en-US", "en_US", "en_US.UTF-8", "en-GB", "engx", "enx",
        "fr", "FR", "pt-BR", "pt_BR.UTF-8", "zh-Hans", "de", "x",
        "c", "C", "POSIX", "C.UTF-8", "und", "zxx", "mul", "UND",
        ".", "-", "_", ".UTF-8", "-US", 1, True, 0,
        # Padded with whitespace Python strips and Java's String.trim does not. The first is the
        # one that matters most: "en" plus an ideographic space must still route to English, and
        # a padded "C" must still abstain rather than pin every request to multilingual.
        "\u00a0en", "en\u00a0", "en\u3000", "\u3000en-US", "C\u00a0", "\u202fund", "fr\u0085",
    ]

    schemas = [
        {},
        {"a": {"type": "noul", "instructions": "x"}},
        # Option ORDER is positional in render_options, so two orders are two schemas and must
        # not share a forward pass.
        {"q": {"type": "choice", "instructions": "x", "criteria": {"a": "1", "b": "2"}}},
        {"q": {"type": "choice", "instructions": "x", "criteria": {"b": "2", "a": "1"}}},
        {"q": {"type": "score", "instructions": "x", "criteria": ["low", "high"]}},
        {"b": {"type": "noul", "instructions": "x"}, "a": {"type": "noul", "instructions": "y"}},
        {"q": {"type": "noul", "instructions": "café 中文"}},
    ]

    long_english = ("The customer opened this ticket yesterday and we have asked for a "
                    "screenshot. The browser console shows no errors. ")
    cases = [
        # ---- explicit model wins over everything
        ("explicit-model-english", {"state": "अपने खाते",
                                    "model": "english"}),
        ("explicit-model-alias-en", {"state": "अपने", "model": "en"}),
        ("explicit-model-alias-multi", {"state": "plain english here", "model": "multi"}),
        ("explicit-model-alias-typed", {"state": "plain english here", "model": "typed"}),
        ("explicit-model-uppercase", {"state": "plain english here", "model": "MULTILINGUAL"}),
        ("explicit-model-padded", {"state": "plain english here", "model": "  english  "}),
        # ---- explicit task next
        ("explicit-task-typed-underscore", {"state": "plain english", "task": "typed_decisions"}),
        ("explicit-task-typed-hyphen", {"state": "plain english", "task": "typed-decisions"}),
        ("explicit-task-english", {"state": "अपने", "task": "english"}),
        # ---- detected workflow, only when opted in
        ("workflow-detected-off", {"state": "plain english",
                                   "questions": _noul_set(_WORKFLOW_IDS["customer_service"])}),
        ("workflow-detected-on", {"state": "plain english",
                                  "questions": _noul_set(_WORKFLOW_IDS["customer_service"]),
                                  "auto_task_detection": True}),
        ("workflow-invoice-on", {"state": "plain english",
                                 "questions": _noul_set(_WORKFLOW_IDS["invoice_processing"]),
                                 "auto_task_detection": True}),
        ("workflow-security-on", {"state": "plain english",
                                  "questions": _noul_set(_WORKFLOW_IDS["security_incidents"]),
                                  "auto_task_detection": True}),
        ("workflow-trace-on", {"state": "plain english",
                               "questions": _noul_set(_WORKFLOW_IDS["agent_trace_observability"]),
                               "auto_task_detection": True}),
        # a superset is not a match: an unrelated schema holding `urgency` must not be captured
        ("workflow-superset-on", {"state": "plain english",
                                  "questions": _noul_set(
                                      _WORKFLOW_IDS["customer_service"] + ["extra"]),
                                  "auto_task_detection": True}),
        ("workflow-subset-on", {"state": "plain english",
                                "questions": _noul_set(
                                    _WORKFLOW_IDS["customer_service"][:-1]),
                                "auto_task_detection": True}),
        # the workflow is still REPORTED when a later branch decides, which is why it is a field
        ("workflow-reported-with-lang", {"state": "plain english",
                                         "questions": _noul_set(_WORKFLOW_IDS["customer_service"]),
                                         "lang": "fr"}),
        # ---- explicit lang
        ("lang-en", {"state": "अपने खाते", "lang": "en"}),
        ("lang-en-us", {"state": "अपने", "lang": "en-US"}),
        ("lang-posix", {"state": "plain english words here now", "lang": "en_US.UTF-8"}),
        ("lang-fr", {"state": "plain english words here now", "lang": "fr"}),
        ("lang-blank-falls-through", {"state": "plain english words here now", "lang": "   "}),
        ("lang-agnostic-C-falls-through", {"state": "plain english words here now", "lang": "C"}),
        ("lang-und-falls-through", {"state": "अपने खाते",
                                    "lang": "und"}),
        # ---- lang_guess, per call and installed
        ("guess-per-call-pt", {"state": "plain english words here now", "lang_guess": "pt"}),
        ("guess-per-call-en", {"state": "अपने", "lang_guess": "en"}),
        ("guess-installed-pt", {"state": "plain english words here now",
                                "router_lang_guess": "pt"}),
        ("guess-per-call-beats-installed", {"state": "plain english words here now",
                                            "lang_guess": "en", "router_lang_guess": "pt"}),
        ("guess-abstains-falls-through", {"state": "अपने", "lang_guess": "C"}),
        ("guess-after-lang", {"state": "plain english words here now", "lang": "fr",
                              "lang_guess": "en"}),
        # ---- detection branches
        ("detect-no-letters", {"state": "12345 !!! ---"}),
        ("detect-no-letters-default-multi", {"state": "12345 !!! ---",
                                             "default": "multilingual"}),
        ("detect-non-latin-hindi", {"state": "मैं अपने "
                                             "खाते में"}),
        ("detect-non-latin-korean", {"state": "계정에 로그인할 "
                                              "수 없어요"}),
        ("detect-non-latin-partial", {"state": "Order ACME-99281 shipped but the label is wrong "
                                               "注文番号が違いま"
                                               "すよ"}),
        ("detect-identified-language", {"state": "Você pode me mandar a nota fiscal do "
                                                 "pedido que eu fiz ontem?"}),
        ("detect-mixed-segment", {"state": long_english
                                  + "\nNao consigo entrar na minha conta e a senha nao funciona"}),
        ("detect-undecided-with-diacritics",
         {"state": "Nie mogę się zalogować na swoje konto, hasło nie działa"}),
        ("detect-undecided-no-diacritics", {"state": "Quero cancelar"}),
        ("detect-undecided-default-multi", {"state": "Quero cancelar",
                                            "default": "multilingual"}),
        ("detect-english", {"state": "I cannot log in to my account and the password reset email "
                                     "never arrives."}),
        ("detect-none-state", {"state": None}),
        ("detect-structured-state", {"state": {"id": "T-1", "msg": "Ich kann mich nicht in mein "
                                                                   "Konto einloggen und das "
                                                                   "Passwort"}}),
        # one eighth of the letters non-Latin: the percentage is exactly 12.5, where half-even
        # prints 12 and half-up prints 13
        ("detect-percent-halfway", {"state": "Set the threshold values to Α and rerun"}),
        # The two reasons that carry a percentage, at a share where the rounding mode is visible.
        # Seventy Latin letters and ten lowercase Greek ones is a non-Latin share of exactly
        # 10/80 = 0.125, so the reason reads "12% of letters" with CPython's half-to-even %.0f and
        # "13%" with `String.format`. Without this case the router could misreport a percentage it
        # puts in front of a user and every other route case would still pass.
        ("detect-percent-halfway-non-latin",
         {"state": " ".join(["abcdefg"] * 10)
                   + " \u03b1\u03b2\u03b3\u03b4\u03b5 \u03b6\u03b7\u03b8\u03b9\u03ba"}),
        # And the same on the other percentage: five accented characters in exactly forty
        # CHARACTERS -- the rate is measured over every character, not every letter -- is 0.125,
        # in a state whose language stays unidentified. The trailing "xx" is what makes it forty;
        # at thirty-eight the rate is 0.1316 and rounds the same way either side, which is how the
        # first attempt at this case passed while proving nothing.
        ("detect-percent-halfway-diacritics",
         {"state": "\u00e9\u00e9\u00e9\u00e9\u00e9 zz ww qq vv bb nn mm hh kk ll jjxx"}),
        # a mixed segment holding a no-break space and a quote, so the reason's repr has to escape
        ("detect-mixed-segment-hostile",
         {"state": long_english + "\nNao consigo entrar na 'minha' conta e a senha nao "
                                  "funciona de jeito nenhum"}),
    ]

    def route_case(options):
        router_kwargs = {}
        if "default" in options:
            router_kwargs["default"] = options["default"]
        if "auto_task_detection" in options:
            router_kwargs["auto_task_detection"] = options["auto_task_detection"]
        if "router_lang_guess" in options:
            router_kwargs["lang_guess"] = options["router_lang_guess"]
        instance = mod.Router(**router_kwargs)
        decision = instance._route(
            options.get("state"),
            options.get("questions"),
            model=options.get("model"),
            task=options.get("task"),
            lang=options.get("lang"),
            lang_guess=options.get("lang_guess"),
        )
        detection = decision.get("detection")
        return {
            "options": {k: v for k, v in options.items() if k != "state"},
            "state": _state_repr(options.get("state")),
            "decision": {
                "model": decision["model"],
                "repo": decision["repo"],
                "reason": decision["reason"],
                "workflow": decision.get("workflow"),
                "detection": None if detection is None else {
                    "script": detection["script"],
                    "language": detection["language"],
                    "is_english": detection["is_english"],
                    "language_undecided": detection["language_undecided"],
                    "non_latin_fraction": detection["non_latin_fraction"],
                    "diacritic_rate": detection["diacritic_rate"],
                    "mixed_segment": detection["mixed_segment"],
                },
            },
        }

    return {
        "bundle_repo": mod.BUNDLE_REPO,
        "default_models": {k: list(mod._split(v)) for k, v in mod.DEFAULT_MODELS.items()},
        "standalone_models": {k: list(mod._split(v)) for k, v in mod.STANDALONE_MODELS.items()},
        "aliases": dict(mod._ALIASES),
        "repo_strings": {k: mod._repo_str(v) for k, v in mod.DEFAULT_MODELS.items()},
        "standalone_repo_strings": {k: mod._repo_str(v)
                                    for k, v in mod.STANDALONE_MODELS.items()},
        "max_loaded_default": 2,
        "normalise_name": {name: normalise(name)
                           for name in names + aliases + hostile_names},
        "resolve_model_spec": {name: spec(name)
                               for name in names + aliases + hostile_names},
        "typed_decision_workflows": {k: sorted(v)
                                     for k, v in mod._TYPED_DECISION_WORKFLOWS.items()},
        "match_workflow": [
            [sorted(ids), mod.match_typed_decisions_workflow(_noul_set(ids))]
            for ids in list(_WORKFLOW_IDS.values())
            + [_WORKFLOW_IDS["customer_service"] + ["extra"],
               _WORKFLOW_IDS["customer_service"][:-1],
               ["urgency"], [], ["action", "category", "churn_risk", "needs_human", "urgency",
                                 "action"]]
        ],
        "english_from_code": [[code, mod._english_from_code(code)] for code in english_codes],
        "question_schema": [[schema, mod._question_schema(schema)] for schema in schemas],
        "routes": [dict(route_case(options), name=name) for name, options in cases],
    }
def _route_batch_state(state):
    """`_state_repr`, plus a `pairs` form for a mapping whose keys JSON cannot spell."""
    if isinstance(state, dict) and any(type(key) is not str for key in state):
        return {"kind": "pairs", "value": [[type(k).__name__, str(k), v] for k, v in state.items()]}
    return _state_repr(state)


def route_batch():
    """`Router.route_batch`, `explain` and `predict_batch(diagnostics=...)`, from a real Router.

    `explain` adds `detection["diagnostic"]`, which names the rule that decided and, for a segment
    or value verdict, the leaf it came from. Every reason has a case, and the generator refuses to
    write a fixture that has lost one.
    """
    from laya import router as mod

    long_english = ("Our production API has been returning 503 errors since this morning and "
                    "every request from our integration is failing, so please restore the "
                    "service as soon as you can because we are losing orders.")
    portuguese = "Nao consigo entrar na minha conta e a senha nao funciona"
    explained = [
        ("no-letters", "12345 !!! ---"),
        ("non-latin", "\u0915\u0943\u092a\u092f\u093e \u092e\u0947\u0930\u0940 "
                      "\u092e\u0926\u0926 \u0915\u0930\u0947\u0902"),
        ("insufficient-words", "Quero cancelar"),
        ("short-swedish", "glomt losenord"),
        ("language-evidence", "I cannot log in to my account and the password reset email never "
                              "arrives."),
        ("no-language-evidence", "zorp blatt quux frobnicate wibble"),
        ("caps-veto", "MON DES EST LA"),
        ("caps-filtered", "please check MON DES EST LA today"),
        ("non-english-markers", "Nie mog\u0119 si\u0119 zalogowa\u0107 na swoje konto, "
                                "has\u0142o nie dzia\u0142a"),
        ("segment", long_english + "\n" + portuguese),
        ("segment-nested", {"subject": long_english,
                            "items": [1, {"body": long_english + "\r\n\n  " + portuguese}]}),
        ("segment-list", [long_english, portuguese]),
        ("segment-bytes", {"a": long_english, "raw": portuguese.encode("utf-8")}),
        ("value-named", {"a": (long_english + " ") * 30, "b": portuguese}),
        ("value-non-latin", {"a": (long_english + " ") * 30,
                             "b": "\u043f\u043e\u043c\u043e\u0433\u0438\u0442\u0435 "
                                  "\u043c\u043d\u0435 \u0441\u0440\u043e\u0447\u043d\u043e"}),
        ("value-diacritic", {"a": long_english,
                             "b": "ok\nWIE SP\u00c4T IST ES IN K\u00d6LN"}),
        ("value-larger-wins", {"a": (long_english + " ") * 30, "b": portuguese,
                               "c": portuguese + " de jeito nenhum hoje"}),
        ("path-key-at-limit", {"a": long_english, "k" * 128: portuguese}),
        ("path-key-too-long", {"a": long_english, "k" * 129: portuguese}),
        ("path-key-astral-at-limit", {"a": long_english, "\U0001d400" * 128: portuguese}),
        ("path-key-int", {1: long_english, 2 ** 63 - 1: portuguese}),
        ("path-key-int-negative", {1: long_english, -(2 ** 63) + 1: portuguese}),
        ("path-key-int-too-wide", {1: long_english, 2 ** 63: portuguese}),
        ("path-key-int-min", {1: long_english, -(2 ** 63): portuguese}),
        ("path-key-bool", {1: long_english, False: portuguese}),
        ("english-structured", {"a": long_english, "b": "thanks"}),
    ]

    def route_explained(name, state):
        decision = mod.Router().route(state, explain=True)
        encoded = state
        if name == "segment-bytes":
            encoded = dict(state, raw={"bytes": list(state["raw"])})
        return {"name": name, "state": _route_batch_state(encoded),
                "model": decision["model"], "reason": decision["reason"],
                "detection": decision["detection"]}

    cases = [route_explained(name, state) for name, state in explained]
    reasons = {case["detection"]["diagnostic"]["reason"] for case in cases}
    wanted = {"no_letters", "non_latin_script", "insufficient_words", "short_swedish",
              "language_evidence", "no_language_evidence", "caps_veto", "caps_filtered",
              "non_english_markers", "named_segment", "named_value", "non_latin_value",
              "diacritic_value"}
    if reasons != wanted:
        raise ValueError("gen_fixtures: diagnostic reasons missing %s, unexpected %s"
                         % (sorted(wanted - reasons), sorted(reasons - wanted)))

    workflow = _noul_set(_WORKFLOW_IDS["customer_service"])
    plain = _noul_set(["urgent"])
    requests = [
        {"state": "I cannot log in to my account and the reset email never arrives.",
         "questions": plain},
        {"state": "I cannot log in to my account and the reset email never arrives.",
         "questions": plain, "model": "ml"},
        {"state": "plain english", "questions": plain, "task": "typed_decisions"},
        {"state": "plain english words here now", "questions": plain, "lang": "fr"},
        {"state": "plain english words here now", "questions": plain, "lang_guess": "pt"},
        {"state": long_english + "\n" + portuguese, "questions": workflow},
        {"state": "12345", "questions": plain},
        {"state": "Quero cancelar", "questions": workflow, "lang": " "},
    ]

    def batch_case(name, batch, explain, **router_kwargs):
        events = []

        class Trace:
            def on_route(self, ctx):
                events.append(ctx.decision["model"])

        decisions = mod.Router(hooks=[Trace()], **router_kwargs).route_batch(batch, explain=explain)
        return {"name": name, "explain": explain, "options": router_kwargs, "requests": batch,
                "on_route": events,
                "decisions": [{"model": d["model"], "repo": d["repo"], "reason": d["reason"],
                               "workflow": d.get("workflow"), "detection": d.get("detection")}
                              for d in decisions]}

    batches = [
        batch_case("mixed", requests, False),
        batch_case("mixed-explained", requests, True),
        batch_case("workflow-and-default", requests, True,
                   auto_task_detection=True, default="english", lang_guess="C"),
        batch_case("empty", [], True),
    ]

    class Agent:
        def predict_batch(self, states, questions, batch_size=None, sort_by_length=False):
            return [{"answers": {}, "usage": {"input_tokens": 1, "output_tokens": 0}}
                    for _ in states]

    def diagnostics_case(name, groups, batch_size=None, sort_by_length=True):
        # `groups` is [model, question id, count, how many of them a start hook answers].
        batch, skips = [], []
        for model, qid, count, skipped in groups:
            for n in range(count):
                batch.append({"state": "state %d" % len(batch), "model": model,
                              "questions": _noul_set([qid])})
                skips.append(n < skipped)
        def on_start(ctx):
            # Starts run per checkpoint group, so look the request up by its state.
            if skips[int(ctx.states[0].split()[1])]:
                ctx.skip([{"answers": {}, "usage": {"input_tokens": 1, "output_tokens": 0}}])

        instance = mod.Router(max_loaded=3)
        for model in ("english", "multilingual"):
            instance.attach(model, Agent())
        diagnostics = {}
        instance.predict_batch(batch, batch_size=batch_size, sort_by_length=sort_by_length,
                               on_predict_start=on_start, diagnostics=diagnostics)
        return {"name": name, "groups": groups, "batch_size": batch_size,
                "sort_by_length": sort_by_length, "report": diagnostics.get("sort_by_length")}

    mixed = [["english", "a", 3, 0], ["english", "b", 2, 0], ["multilingual", "a", 5, 0]]
    diagnostics = [
        diagnostics_case("two-per-pass", mixed, batch_size=2),
        diagnostics_case("size-equals-group", mixed, batch_size=3),
        diagnostics_case("no-batch-size", mixed),
        diagnostics_case("batch-size-one", mixed, batch_size=1),
        diagnostics_case("not-sorting", mixed, batch_size=2, sort_by_length=False),
        diagnostics_case("some-skipped", [["english", "a", 4, 2], ["multilingual", "a", 3, 3]],
                         batch_size=2),
        diagnostics_case("all-skipped", [["english", "a", 3, 3]], batch_size=2),
        diagnostics_case("empty", [], batch_size=2),
    ]
    return {"explain": cases, "batches": batches, "diagnostics": diagnostics}


# A deterministic stand-in for a real embedder, so the ranking can be gated across languages.
# FNV-1a over the UTF-8 bytes of "text:component", mapped into [-1, 1). Chosen because it is
# exactly reproducible in any language with 64-bit integer arithmetic -- no floating point, no
# library, no seeded PRNG whose stream differs between runtimes. A real bi-encoder cannot be put
# in a fixture; what needs gating is the ranking, the tie order and the passthrough rule, and those
# do not care where the vectors came from.
_FNV_OFFSET = 0xCBF29CE484222325
_FNV_PRIME = 0x100000001B3
_FNV_MASK = 0xFFFFFFFFFFFFFFFF
_EMBED_DIM = 8


def _fnv1a(data: bytes) -> int:
    value = _FNV_OFFSET
    for byte in data:
        value = ((value ^ byte) * _FNV_PRIME) & _FNV_MASK
    return value


def _stub_embed(texts):
    import numpy as np

    rows = []
    for text in texts:
        row = []
        for component in range(_EMBED_DIM):
            key = ("%s:%d" % ("" if text is None else text, component)).encode("utf-8")
            row.append((_fnv1a(key) % 2000) / 1000.0 - 1.0)
        rows.append(row)
    return np.asarray(rows, dtype=np.float64)


class _FakeAgent:
    """Records what `predict_shortlist` actually asked, which is the thing to gate."""

    def __init__(self):
        self.seen = None

    def predict(self, state, questions, **kwargs):
        self.seen = {
            "questions": {qid: dict(qdef) for qid, qdef in questions.items()},
            "kwargs": {k: v for k, v in sorted(kwargs.items())},
        }
        return {"answers": {qid: {"stub": True} for qid in questions}, "model": "stub"}


def shortlist():
    """`laya.shortlist`'s ranking, its edge cases, and what it hands to `predict`.

    Choice options share one `head_max_len`, so a large label set leaves a few tokens per label.
    Shortlisting embeds the state and each option, keeps the top k, and runs ONE predict on the
    reduced set. The parts that need gating are not the embedding -- a caller supplies that -- but
    the ranking rules around it, and each of them is a place a port goes wrong silently:

      * the sort is STABLE and descending, so a tie keeps the earlier label. `argsort` without
        `kind="mergesort"` reorders ties, which changes which labels survive at the cut.
      * the score is a SIGNED cosine, not a similarity floor. A label scoring 0 -- no signal, or a
        non-finite vector treated as none -- outranks one scoring negative, and k drops the
        negatives first.
      * a zero-norm query scores everything 0, so the kept set is the first k in criteria order.
      * non-finite components become 0 rather than propagating or raising.
      * k >= the label count is a passthrough: the labels come back in criteria order, scores are
        None, and the embedder is NEVER called.
    """
    from laya import shortlist as mod

    criteria_small = {"refund": "money back", "technical": "a bug", "billing": "an invoice"}
    criteria_large = {
        "card_arrival": "where is my new card",
        "card_delivery_estimate": "when will the card arrive",
        "card_not_working": "the card is declined",
        "cash_withdrawal_charge": "charged for an ATM withdrawal",
        "declined_card_payment": "a payment was declined",
        "direct_debit_payment_not_recognised": "an unrecognised direct debit",
        "exchange_rate": "what rate was applied",
        "failed_transfer": "a transfer did not arrive",
        "lost_or_stolen_card": "the card is gone",
        "pending_card_payment": "a payment is still pending",
        "refund_not_showing_up": "a refund has not arrived",
        "request_refund": "I want money back",
        "reverted_card_payment": "a payment was reversed",
        "top_up_failed": "a top up did not work",
        "transfer_fee_charged": "charged a fee for a transfer",
        "verify_my_identity": "identity verification",
        "wrong_amount_of_cash_received": "the ATM gave the wrong amount",
    }
    criteria_tied = {"a": None, "b": None, "c": None, "d": None}
    criteria_one = {"only": "the only option"}

    states = {
        "string": "My card was charged twice for the same order last Tuesday.",
        "structured": {"subject": "duplicate charge", "body": "billed twice in March"},
        "empty": "",
        "none": None,
        "non_latin": "注文が届きません",
    }

    cases = []

    def record(name, state, criteria, k, instructions=None):
        labels, scores = mod.shortlist_choice(
            state, criteria, _stub_embed, k, instructions=instructions, return_scores=True)
        items = mod._criteria_items(criteria)
        cases.append({
            "name": name,
            "state": _state_repr(state),
            "criteria": criteria,
            "k": k,
            "instructions": instructions,
            "query_text": mod._query_text(state, instructions),
            "option_texts": mod._option_texts(items),
            "labels": list(labels),
            "scores": None if scores is None else [_round_score(v) for v in scores],
            "passthrough": scores is None,
            "n": len(items),
            "subset_criteria": (None if scores is None
                                else mod._subset_criteria(criteria, labels)),
        })

    # A NaN score, which numpy's argsort sorts to the END. Java's Double.compare ranks NaN as
    # the LARGEST double, so a descending comparator puts it FIRST unless that is handled -- a
    # different set of labels then survives the cut and the model is asked a different question.
    def nan_embed(texts):
        import numpy as np
        rows = []
        for text in texts:
            if text.startswith("a:") or text == "a" or text.endswith(" a"):
                rows.append([1e200, 1e200])
            elif ":" in text and text.split(":")[0] == "b":
                rows.append([1.0, 0.0])
            elif ":" in text and text.split(":")[0] == "c":
                rows.append([0.0, 1.0])
            else:
                rows.append([1e200, 1e200])
        return np.asarray(rows, dtype=np.float64)

    nan_criteria = {"a": "A", "b": "B", "c": "C"}
    nan_labels, nan_scores = mod.shortlist_choice(
        "state", nan_criteria, nan_embed, 2, return_scores=True)
    nan_case = {
        "criteria": nan_criteria,
        "k": 2,
        "option_texts": mod._option_texts(mod._criteria_items(nan_criteria)),
        "query_text": mod._query_text("state", None),
        "sims": [_round_score(v) for v in mod._cosine(
            nan_embed([mod._query_text("state", None)])[0],
            nan_embed(mod._option_texts(mod._criteria_items(nan_criteria))))],
        "labels": list(nan_labels),
        "scores": None if nan_scores is None else [_round_score(v) for v in nan_scores],
    }

    record("large-top-5", states["string"], criteria_large, 5)
    record("large-top-1", states["string"], criteria_large, 1)
    record("large-top-16-of-17", states["string"], criteria_large, 16)
    record("large-k-equals-n", states["string"], criteria_large, 17)
    record("large-k-over-n", states["string"], criteria_large, 99)
    record("small-k-2", states["string"], criteria_small, 2)
    record("one-option-k-1", states["string"], criteria_one, 1)
    record("structured-state", states["structured"], criteria_large, 4)
    record("empty-state", states["empty"], criteria_large, 4)
    record("none-state", states["none"], criteria_large, 4)
    record("non-latin-state", states["non_latin"], criteria_large, 4)
    record("with-instructions", states["string"], criteria_large, 4,
           "What does the customer want in `body`?")
    record("instructions-empty-string", states["string"], criteria_large, 4, "")
    # criteria with no descriptions: the option text is the bare label
    record("no-descriptions", states["string"], criteria_tied, 2)
    # a list of labels is a legal choice criteria in the reference
    record("list-criteria", states["string"], ["alpha", "beta", "gamma", "delta"], 2)

    # --- the cosine itself, on the vectors a port gets wrong
    import numpy as np

    cosine_cases = []
    for name, query, docs in [
        ("ordinary", [1.0, 0.0], [[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]]),
        ("zero-query", [0.0, 0.0], [[1.0, 0.0], [0.0, 1.0]]),
        ("zero-doc", [1.0, 0.0], [[0.0, 0.0], [1.0, 0.0]]),
        ("all-zero", [0.0, 0.0], [[0.0, 0.0]]),
        ("negatives", [1.0, 1.0], [[-1.0, -1.0], [1.0, 1.0], [0.0, 0.0]]),
        ("needs-clipping", [1e-200, 1e-200], [[1e-200, 1e-200]]),
        ("large-magnitudes", [1e200, 1e200], [[1e200, 1e200], [-1e200, 1e200]]),
        ("no-docs", [1.0, 1.0], []),
        # A query whose norm UNDERFLOWS to zero while its dot product does not. Without the
        # zero-norm guard the score would be 1.4e-200 instead of 0 -- a difference no rounded
        # comparison can see, which is why the port asserts this one exactly.
        ("underflowing-query", [1e-200, 1e-200], [[1.0, 1.0]]),
        # A vector whose self-cosine computes just ABOVE 1, so the clamp is observable. Also
        # invisible to a rounded comparison: 1.0000000000000002 and 1.0 agree to twelve decimals.
        ("self-cosine-over-one", [1.0 / 3.0, 1.0 / 3.0, 8.0 / 3.0],
         [[1.0 / 3.0, 1.0 / 3.0, 8.0 / 3.0]]),
    ]:
        q = np.asarray(query, dtype=np.float64)
        d = np.asarray(docs, dtype=np.float64).reshape(len(docs), len(query) if docs else 0)
        if not docs:
            d = np.zeros((0, len(query)), dtype=np.float64)
        # Tagged, not written bare: a vector whose norm overflows gives inf/inf, so the
        # reference's cosine really does return NaN here -- and `NaN` is not JSON. Writing it
        # bare produced a fixture that Python reads back happily and a strict reader rejects.
        cosine_cases.append({"name": name, "query": query, "docs": docs,
                             "sims": [_round_score(v) for v in mod._cosine(q, d)]})

    # --- non-finite components must become zero, not propagate
    nonfinite = []
    for name, rows in [
        ("nan", [[float("nan"), 1.0], [1.0, 0.0]]),
        ("posinf", [[float("inf"), 1.0], [1.0, 0.0]]),
        ("neginf", [[float("-inf"), 1.0], [1.0, 0.0]]),
        ("all-nan", [[float("nan"), float("nan")], [1.0, 0.0]]),
    ]:
        cleaned = mod._embeddings(lambda texts, rows=rows: np.asarray(rows, dtype=np.float64),
                                 ["q", "d"])
        nonfinite.append({"name": name, "rows": [[_json_float(v) for v in row] for row in rows],
                          "cleaned": [[float(v) for v in row] for row in cleaned]})

    # --- refusals: every input the reference rejects, and the message it rejects it with
    refusals = []
    for name, call in [
        ("k-zero", lambda: mod.shortlist_choice("s", criteria_small, _stub_embed, 0)),
        ("k-negative", lambda: mod.shortlist_choice("s", criteria_small, _stub_embed, -1)),
        ("k-bool", lambda: mod.shortlist_choice("s", criteria_small, _stub_embed, True)),
        ("criteria-empty-dict", lambda: mod.shortlist_choice("s", {}, _stub_embed, 2)),
        ("criteria-empty-list", lambda: mod.shortlist_choice("s", [], _stub_embed, 2)),
        ("criteria-wrong-type", lambda: mod.shortlist_choice("s", "nope", _stub_embed, 2)),
        ("criteria-duplicate-label",
         lambda: mod.shortlist_choice("s", ["a", "a"], _stub_embed, 1)),
        ("embed-not-callable", lambda: mod.shortlist_choice("s", criteria_small, None, 2)),
        ("embed-wrong-rows",
         lambda: mod.shortlist_choice("s", criteria_small, lambda t: [[1.0]], 2)),
        ("embed-one-dimensional",
         lambda: mod.shortlist_choice("s", criteria_small, lambda t: [1.0] * (len(t)), 2)),
        ("questions-not-dict",
         lambda: mod.predict_shortlist(_FakeAgent(), "s", [], _stub_embed, 2)),
        ("choice-without-criteria",
         lambda: mod.predict_shortlist(_FakeAgent(), "s",
                                       {"q": {"type": "choice"}}, _stub_embed, 2)),
    ]:
        try:
            call()
            refusals.append({"name": name, "error": None})
        except Exception as failure:
            refusals.append({"name": name, "error": type(failure).__name__,
                             "message": str(failure)})

    # --- what predict_shortlist hands to predict, which is the whole point of the module
    predicts = []
    for name, questions, k in [
        ("choice-reduced", {"intent": {"type": "choice",
                                       "instructions": "What does the customer want?",
                                       "criteria": criteria_large}}, 4),
        ("choice-passthrough", {"intent": {"type": "choice", "instructions": "x",
                                           "criteria": criteria_small}}, 20),
        ("mixed-questions", {
            "intent": {"type": "choice", "instructions": "What?", "criteria": criteria_large},
            "urgent": {"type": "noul", "instructions": "Is this urgent?"},
            "severity": {"type": "score", "instructions": "How bad?",
                         "criteria": ["low", "high"]},
        }, 3),
        ("two-choices", {
            "a": {"type": "choice", "instructions": "A?", "criteria": criteria_large},
            "b": {"type": "choice", "instructions": "B?", "criteria": criteria_small},
        }, 2),
    ]:
        agent = _FakeAgent()
        original = {qid: dict(qdef) for qid, qdef in questions.items()}
        result = mod.predict_shortlist(agent, states["string"], questions, _stub_embed, k)
        predicts.append({
            "name": name,
            "k": k,
            "questions": original,
            "asked": agent.seen["questions"],
            "shortlist": _round_shortlist(result["shortlist"]),
            "caller_questions_unmutated": original == {qid: dict(q)
                                                       for qid, q in questions.items()},
        })

    payload = {
        "score_decimals": _SCORE_DECIMALS,
        "default_k": mod.DEFAULT_SHORTLIST_K,
        "embed_dim": _EMBED_DIM,
        "embed_probe": {text: [float(v) for v in _stub_embed([text])[0]]
                        for text in ["", "a", "refund: money back", states["string"]]},
        "cases": cases,
        "nan_ranking": nan_case,
        "cosine": cosine_cases,
        "nonfinite": nonfinite,
        "cache_counters": _cache_counter_cases(),
        "cache_float32": _cache_float32_cases(),
        "refusals": refusals,
        "predicts": predicts,
    }
    _assert_scores_are_rounded(payload)
    return payload


def _tournament_rank(label):
    """The stand-in model's preference: the lowest FNV-1a of `rank:<label>` wins any group."""
    return _fnv1a(("rank:%s" % label).encode("utf-8"))


class _TournamentRecorder:
    """Answers every choice with its best-ranked label and records each call, in order."""

    def __init__(self):
        self.calls = []

    def predict(self, state, questions, **kwargs):
        from laya import shortlist as mod

        self.calls.append({qid: dict(qdef) for qid, qdef in questions.items()})
        answers = {}
        for qid, qdef in questions.items():
            if qdef.get("type") == "choice":
                labels = [key for key, _value in mod._criteria_items(qdef["criteria"])]
                answers[qid] = {"type": "choice", "choice": min(labels, key=_tournament_rank)}
        return {"model": "stub-%d" % len(self.calls), "answers": answers}


def _asked(questions):
    """A recorded call: each question's type, instructions, labels, and dict criteria verbatim.

    Labels are read without validation, so a call the reference really made with a duplicated
    list label is recorded as made.
    """
    out = {}
    for qid, qdef in questions.items():
        entry = {"type": qdef.get("type"), "instructions": qdef.get("instructions")}
        if qdef.get("type") == "choice":
            entry["labels"] = list(qdef["criteria"])
            if isinstance(qdef["criteria"], dict):
                entry["criteria"] = qdef["criteria"]
        out[qid] = entry
    return out


def tournament():
    """`predict_tournament`'s grouping, rounds and final call, against a deterministic stub model.

    The stub prefers the label with the lowest FNV-1a of `rank:<label>`, reproducible in any
    language, so every call the reference makes -- the groups of each round, their order, the
    winners carried forward and the final cut -- can be replayed by a port and compared exactly.
    """
    from laya import shortlist as mod

    state = "My card was charged twice for the same order last Tuesday."

    def run(questions, group_size=None):
        recorder = _TournamentRecorder()
        before = json.dumps(questions, sort_keys=False)
        kwargs = {} if group_size is None else {"group_size": group_size}
        result = mod.predict_tournament(recorder, state, questions, **kwargs)
        return recorder, result, before == json.dumps(questions, sort_keys=False)

    # Every split size, from the calls the reference actually makes on one bare-label choice.
    splits = []
    sweep = [(g, n) for g in (2, 3, 5) for n in range(1, 41)]
    sweep += [(16, n) for n in (1, 15, 16, 17, 31, 32, 33, 77, 150, 255, 256, 257, 300, 1000)]
    for group_size, n in sweep:
        labels = ["l%04d" % i for i in range(n)]
        recorder, result, _same = run(
            {"q": {"type": "choice", "instructions": "pick", "criteria": labels}}, group_size)
        splits.append({
            "group_size": group_size,
            "n": n,
            "rounds": [[len(q["criteria"]) for q in call.values()] for call in recorder.calls[:-1]],
            "finalists": result["tournament"]["q"]["labels"],
            "choice": result["answers"]["q"]["choice"],
        })

    big = {label: "about " + label for label in ["l%02d" % i for i in range(20)]}
    banking = [
        "card_arrival", "card_delivery_estimate", "card_not_working", "cash_withdrawal_charge",
        "declined_card_payment", "direct_debit_payment_not_recognised", "exchange_rate",
        "failed_transfer", "lost_or_stolen_card", "pending_card_payment",
        "refund_not_showing_up", "request_refund", "reverted_card_payment", "top_up_failed",
        "transfer_fee_charged", "verify_my_identity", "wrong_amount_of_cash_received",
    ]
    cases = []
    for name, questions, group_size in [
        ("default-group-77", {"q": {"type": "choice", "instructions": "pick",
                                    "criteria": ["l%03d" % i for i in range(77)]}}, None),
        ("mixed-group-8", {
            "big": {"type": "choice", "instructions": "pick", "criteria": big},
            "small": {"type": "choice", "instructions": "pick", "criteria": ["x", "y"]},
            "level": {"type": "score", "instructions": "rate", "criteria": ["low", "high"]},
            "urgent": {"type": "noul", "instructions": "Is this urgent?"},
        }, 8),
        ("nothing-to-narrow", {
            "small": {"type": "choice", "instructions": "pick", "criteria": ["x", "y"]},
            "level": {"type": "score", "instructions": "rate", "criteria": ["low", "high"]},
        }, None),
        ("two-choices-different-rounds", {
            "wide": {"type": "choice", "instructions": "Which one?",
                     "criteria": ["w%03d" % i for i in range(300)]},
            "narrow": {"type": "choice", "instructions": "Which other?",
                       "criteria": ["n%02d" % i for i in range(40)]},
        }, None),
        ("described-criteria", {"intent": {
            "type": "choice", "instructions": "What does the customer want?",
            "criteria": dict([(label, None if i % 4 == 0 else ("" if i % 4 == 1 else
                               (i if i % 4 == 2 else label.replace("_", " "))))
                              for i, label in enumerate(banking)])}}, 3),
        ("group-of-one", {"q": {"type": "choice", "instructions": "pick",
                                "criteria": ["e", "d", "c", "b", "a"]}}, 2),
        ("criteria-order-not-sorted", {"q": {"type": "choice", "instructions": "pick",
                                             "criteria": list(reversed(banking))}}, 4),
    ]:
        recorder, result, unchanged = run(questions, group_size)
        cases.append({
            "name": name,
            "group_size": group_size,
            "questions": questions,
            "calls": [_asked(call) for call in recorder.calls],
            "model": result["model"],
            "answers": {qid: answer["choice"] for qid, answer in result["answers"].items()},
            "tournament": result["tournament"],
            "caller_questions_unmutated": unchanged,
        })

    # A model that answers outside the group, with a non-label, or not at all. The reference
    # advances whatever a round answered and fails only on a missing answer (at once) or when a
    # dict-criteria question is cut to a label it lacks.
    class Fixed:
        def __init__(self, mode, label=None):
            self.mode, self.label, self.calls = mode, label, []

        def predict(self, state, questions, **kwargs):
            self.calls.append({qid: dict(qdef) for qid, qdef in questions.items()})
            if self.mode == "missing":
                answers = {}
            elif self.mode == "no-choice":
                answers = {qid: {"type": "noul", "noul": 0.5} for qid in questions}
            else:
                answers = {qid: {"type": "choice", "choice": self.label} for qid in questions}
            return {"model": "fixed-%d" % len(self.calls), "answers": answers}

    def forty(as_list, n=40):
        labels = ["l%02d" % i if n <= 100 else "l%03d" % i for i in range(n)]
        return labels if as_list else {label: "about " + label for label in labels}

    irregular = []
    for name, criteria, mode, label in [
        ("dict-out-of-group", forty(False), "label", "l39"),
        ("list-out-of-group", forty(True), "label", "l39"),
        ("dict-non-label", forty(False), "label", "zzz"),
        ("list-non-label", forty(True), "label", "zzz"),
        ("dict-non-label-next-round", forty(False, 300), "label", "zzz"),
        ("list-non-label-two-rounds", forty(True, 300), "label", "zzz"),
        ("dict-missing-answer", forty(False), "missing", None),
        ("list-missing-answer", forty(True), "missing", None),
        ("dict-answer-without-choice", forty(False), "no-choice", None),
    ]:
        questions = {"q": {"type": "choice", "instructions": "pick", "criteria": criteria}}
        model = Fixed(mode, label)
        row = {"name": name, "group_size": 16, "mode": mode, "label": label,
               "questions": questions}
        try:
            result = mod.predict_tournament(model, state, questions, group_size=16)
            row["error"] = None
            row["answers"] = {qid: a["choice"] for qid, a in result["answers"].items()}
            row["tournament"] = result["tournament"]
        except Exception as failure:
            row["error"] = type(failure).__name__
            row["message"] = str(failure)
        row["calls"] = [_asked(call) for call in model.calls]
        irregular.append(row)

    refusals = []
    for bad in (1, 0, -3):
        try:
            mod.predict_tournament(_TournamentRecorder(), state, {}, group_size=bad)
            refusals.append({"group_size": bad, "error": None})
        except Exception as failure:
            refusals.append({"group_size": bad, "error": type(failure).__name__,
                             "message": str(failure)})

    return {
        "default_group_size": mod.DEFAULT_TOURNAMENT_GROUP,
        "state": state,
        "rank_probe": {label: str(_tournament_rank(label)) for label in ["", "a", "l0001", "注文"]},
        "splits": splits,
        "cases": cases,
        "irregular": irregular,
        "refusals": refusals,
    }


TOURNAMENT_GOLDEN_CASES = [
    ("banking-default-group", "My new card still has not arrived after two weeks.", {
        "intent": {"type": "choice", "instructions": "What does the customer want?",
                   "criteria": [
                       "activate_my_card", "age_limit", "apple_pay_or_google_pay",
                       "atm_support", "automatic_top_up", "balance_not_updated_after_bank_transfer",
                       "beneficiary_not_allowed", "cancel_transfer", "card_about_to_expire",
                       "card_acceptance", "card_arrival", "card_delivery_estimate",
                       "card_linking", "card_not_working", "card_payment_fee_charged",
                       "card_payment_not_recognised", "card_swallowed", "cash_withdrawal_charge",
                       "change_pin", "compromised_card", "contactless_not_working",
                       "country_support", "declined_card_payment", "declined_cash_withdrawal",
                       "declined_transfer", "edit_personal_details", "exchange_charge",
                       "exchange_rate", "failed_transfer", "fiat_currency_support",
                       "get_physical_card", "lost_or_stolen_card", "lost_or_stolen_phone",
                       "order_physical_card", "passcode_forgotten", "pending_card_payment",
                       "refund_not_showing_up", "request_refund", "terminate_account",
                       "top_up_failed"]},
    }, None),
    ("mixed-group-8", "We were billed twice for March and want a refund today.", {
        "dept": {"type": "choice", "instructions": "Which team owns this?",
                 "criteria": {"billing": "invoices and charges", "refunds": "money sent back",
                              "fraud": "unauthorised activity", "cards": "card problems",
                              "transfers": "bank transfers", "loans": "credit and loans",
                              "savings": "savings products", "kyc": "identity checks",
                              "support": "general help", "legal": "complaints and law",
                              "sales": "new products", "tech": "app bugs"}},
        "urgent": {"type": "noul", "instructions": "This needs a human today."},
    }, 8),
    ("nothing-to-narrow", "The app crashes when I open statements.", {
        "intent": {"type": "choice", "instructions": "What is wrong?",
                   "criteria": {"bug": "the app fails", "billing": "a charge", "other": "else"}},
    }, None),
]


def tournament_golden():
    """`predict_tournament` on a real graph: every call's answers and the final usage.

    Needs an exported graph, like `predict.json`, and records `skipped` without one. A round's
    winners decide what the next call is asked, so each case is checked here to have a decisive
    answer in every group: a near-tie would make the replay platform-dependent.
    """
    import os

    graph = os.environ.get("LAYA_ONNX_GRAPH")
    model = os.environ.get("LAYA_PREDICT_MODEL", "multilingual")
    rig = os.environ.get("LAYA_FIXTURE_CHECKPOINTS", DEFAULT_CHECKPOINT_ROOT)
    if not graph or not os.path.exists(graph):
        return {"skipped": "set LAYA_ONNX_GRAPH to an exported laya.onnx to record this family"}
    checkpoint = os.path.join(rig, model)
    for needed in ("rl_agent_config.json", "tokenizer/tokenizer.json"):
        if not os.path.isfile(os.path.join(checkpoint, *needed.split("/"))):
            return {"skipped": "set LAYA_FIXTURE_CHECKPOINTS to a root whose %s checkpoint has "
                               "%s, to record this family" % (model, needed)}
    from laya import shortlist as mod
    from laya.onnx_agent import ONNXAgent

    agent = ONNXAgent(checkpoint, onnx_path=graph)

    class Recording:
        def __init__(self):
            self.calls = []

        def predict(self, state, questions, **kwargs):
            result = agent.predict(state, questions, **kwargs)
            self.calls.append({"asked": _asked(questions), "answers": result["answers"],
                               "usage": result["usage"]})
            return result

    cases = []
    for name, state, questions, group_size in TOURNAMENT_GOLDEN_CASES:
        recording = Recording()
        kwargs = {} if group_size is None else {"group_size": group_size}
        result = mod.predict_tournament(recording, state, questions, **kwargs)
        for call in recording.calls[:-1]:
            for qid, answer in call["answers"].items():
                top = sorted(answer["probabilities"].values(), reverse=True)
                if len(top) > 1 and top[0] - top[1] <= 1e-3:
                    raise AssertionError("%s: round answer %s is not decisive" % (name, qid))
        cases.append({"name": name, "state": state, "group_size": group_size,
                      "questions": questions, "calls": recording.calls,
                      "model": result["model"], "tournament": result["tournament"]})
    return {"checkpoint": model, "graph": os.path.basename(graph), "cases": cases}


# How many decimals of a cosine are safe to record. The reference computes its scores with
# `np.dot(matrix, vector)`, a BLAS matrix-vector product, and how BLAS blocks that accumulation
# differs between implementations -- measured here: on Apple Accelerate one row of a four-row
# product differs from the same row computed on its own, in the last bit. So the raw score is not
# reproducible across machines, let alone across languages: recording it verbatim would make this
# fixture disagree with itself between a developer's macOS and CI's Linux, and the drift gate would
# fail for a reason that has nothing to do with any port.
#
# Twelve decimals is about four orders of magnitude tighter than any porting error that has ever
# shown up in this repository, and about four orders LOOSER than the 1e-16 BLAS spread, so it
# separates the two cleanly. What stays exact is the LABEL ORDER, which is the only thing a
# consumer can observe -- and the thing a ranking bug actually changes.
# Nine, measured rather than chosen. A cosine here is a dot product of 8-dimensional unit
# vectors, and BLAS blocking moves the last bit: the worst difference between numpy's `dot` and a
# sequential sum over 4,000 random pairs is 2.22e-16, about one ULP near 1.
#
# A decimal snapshot of a platform-dependent float can always straddle a rounding boundary, so the
# only question is how often. With 194 floats in this file the chance that at least one lands
# within the BLAS error of a boundary is about 8.3% at twelve decimals -- which is what happened:
# the drift gate failed on Linux x64 while reproducing exactly on arm64, with the same numpy,
# torch and transformers pins. At nine it is 0.0085%, and nine is still three orders of magnitude
# finer than any real porting bug: a wrong normalisation, a missing clamp or an inverted tie order
# moves a score in the third decimal, not the tenth.
_SCORE_DECIMALS = 9


def _cache_counter_cases():
    """What `cached_embed_fn`'s counters report, call by call.

    Recorded because the two counters are on the same basis and it is easy to put them on
    different ones: `hits` counts OCCURRENCES and so does `misses`, so `hits + misses` equals the
    number of texts looked up. Counting misses per DISTINCT text instead -- which is the obvious
    reading of "embed each text once" -- breaks that identity on the very first repeated text.
    """
    from laya import shortlist as mod

    calls = []
    embedder = mod.cached_embed_fn(_stub_embed, maxsize=64)
    for texts in (["a", "a", "b"], ["a", "b", "c"], ["q", "a"]):
        embedder(list(texts))
        info = embedder.cache_info()
        calls.append({"texts": list(texts), "size": info["size"], "maxsize": info["maxsize"],
                      "hits": info["hits"], "misses": info["misses"]})
    return calls


def _cache_float32_cases():
    """Rows and rankings from `cached_embed_fn`, pinning its float32 narrowing and overflow.

    Python's `cached_embed_fn` casts freshly embedded rows with `np.asarray(raw, dtype=np.float32)`
    and then runs `np.nan_to_num(..., nan=0.0, posinf=0.0, neginf=0.0)`. A port that keeps float64
    rows differs on values not exactly representable in float32 (0.1, 1/3, float32 subnormals) and
    keeps finite doubles beyond float32 range (3.4028235677973366e38, 1e300) instead of overflowing
    them to inf and zeroing them.
    """
    import warnings
    import numpy as np
    from laya import shortlist as mod

    row_inputs = [
        ("rounding", [0.1, 1.0 / 3.0, -0.1, 1e-40]),
        ("overflow-and-specials", [
            3.4028235677973366e38, 1e300, -1e300, -0.0,
            float("nan"), float("inf"), float("-inf"),
        ]),
    ]
    rows = []
    for name, values in row_inputs:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            wrapped = mod.cached_embed_fn(
                lambda texts, vals=values: np.asarray([vals for _ in texts], dtype=np.float64),
                maxsize=16,
            )
            first = wrapped(["x"])[0]
            second = wrapped(["x"])[0]
        assert np.array_equal(first, second), "%s: cached repeat differed" % name
        rows.append({
            "name": name,
            "input": [_json_float(v) for v in values],
            "expected": [_json_float(float(v)) for v in first],
        })

    ranking_specs = [
        ("overflow-changes-order", "s", {"huge": "h", "neg": "n", "pos": "p"}, 2, {
            "s": [1.0, 0.0],
            "huge: h": [1e40, 0.0],
            "neg: n": [-1.0, 0.0],
            "pos: p": [0.1, 1.0 / 3.0],
        }),
        ("rounding-shifts-scores", "s", {"a": "a", "b": "b", "c": "c"}, 2, {
            "s": [0.1, 1.0 / 3.0],
            "a: a": [0.3, 0.7],
            "b: b": [0.7, 0.3],
            "c: c": [1e-40, 1.0],
        }),
    ]
    rankings = []
    for name, state, criteria, k, vectors in ranking_specs:
        def stub(texts, vecs=vectors):
            return np.asarray([vecs[t] for t in texts], dtype=np.float64)

        u_labels, u_scores, _, _ = mod._rank(state, criteria, stub, k, None)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            c_labels, c_scores, _, _ = mod._rank(
                state, criteria, mod.cached_embed_fn(stub, maxsize=16), k, None
            )
        rankings.append({
            "name": name,
            "state": state,
            "criteria": criteria,
            "k": k,
            "vectors": vectors,
            "unwrapped": {
                "labels": u_labels,
                "scores": [_round_score(v) for v in u_scores],
            },
            "cached": {
                "labels": c_labels,
                "scores": [_round_score(v) for v in c_scores],
            },
        })

    return {"rows": rows, "rankings": rankings}


def _round_shortlist(shortlist):
    """Round the scores inside a `predict_shortlist` result, as the `cases` section rounds.

    The reference's rankings were being handed through VERBATIM here, so their scores were raw
    float64 -- sixteen and seventeen significant digits -- while the same numbers in `cases` went
    through `_round_score`. That is the drift the build lane caught: three values in this section
    differed in their last bit between arm64 and x64, because the recorded form kept every bit
    there was to differ in.
    """
    out = {}
    for question_id, ranking in shortlist.items():
        copy = dict(ranking)
        scores = copy.get("scores")
        if scores is not None:
            copy["scores"] = [_round_score(v) for v in scores]
        out[question_id] = copy
    return out


def _assert_scores_are_rounded(payload):
    """Refuse to emit a shortlist fixture holding a score finer than the recorded precision.

    The bug this prevents was not the precision, it was a MISSED call site: one section rounded and
    another did not, and nothing said so. A grep for `_round_score` found two call sites and both
    looked right; what was wrong was a third place that needed one and had none. So the check is on
    the OUTPUT rather than on the code -- every float under a "scores" key, anywhere in the family,
    at any depth.
    """
    bad = []

    def walk(node, path):
        if isinstance(node, dict):
            for key, value in node.items():
                if key == "scores" and isinstance(value, list):
                    for i, score in enumerate(value):
                        if not isinstance(score, float):
                            continue        # a tagged non-finite, which has no decimals
                        if score != round(score, _SCORE_DECIMALS):
                            bad.append(("%s/scores[%d]" % (path, i), score))
                else:
                    walk(value, path + "/" + str(key))
        elif isinstance(node, list):
            for i, value in enumerate(node):
                walk(value, path + "[%d]" % i)

    walk(payload, "")
    if bad:
        lines = "\n".join("    %s = %r" % (where, value) for where, value in bad[:10])
        raise SystemExit(
            "gen_fixtures: %d score(s) are recorded finer than %d decimals, so the fixture cannot "
            "survive a different BLAS:\n%s\n  round them with _round_score at the site that "
            "emits them." % (len(bad), _SCORE_DECIMALS, lines))


def _round_score(value):
    """A cosine rounded to a precision BLAS blocking is unlikely to move, or tagged if non-finite.

    NOT "cannot move" -- that is what this said, and it was wrong. See _SCORE_DECIMALS.
    """
    value = float(value)
    if value != value or value in (float("inf"), float("-inf")):
        return _json_float(value)
    return round(value, _SCORE_DECIMALS)


def _json_float(value):
    """NaN and the infinities have no JSON spelling, so they are tagged for a port to rebuild."""
    if value != value:
        return "nan"
    if value == float("inf"):
        return "inf"
    if value == float("-inf"):
        return "-inf"
    return value

def tokenizer_ids():
    """Exact token ids per checkpoint for a corpus designed to break a port.

    Ids, not answers: a tokenizer divergence that changes an answer is almost impossible to
    localise from the answer, and trivial from the ids. Each checkpoint records what it IS as well
    -- model type, pre-tokenizer, normaliser, vocab and merge counts, special ids -- so a fixture
    generated against a different checkpoint cannot be mistaken for a matching one.
    """
    import os

    from laya.common import encode_text

    rig = os.environ.get("LAYA_FIXTURE_CHECKPOINTS",
                         DEFAULT_CHECKPOINT_ROOT)
    out = {}
    for name in ("english", "multilingual"):
        root = os.path.join(rig, name)
        if not os.path.isdir(root):
            out[name] = {"skipped": "checkpoint not present at %s" % root}
            continue
        # Resolve the tokenizer directory EXACTLY as laya resolves it at run time:
        # `os.path.join(model_dir, "tokenizer")`, falling back to the configured encoder
        # (`onnx_agent.py:156`, `agent.py:235`). Searching for the shortest path containing a
        # `tokenizer.json` is not the same thing and silently picked the wrong directory: the
        # multilingual checkpoint ships `tokenizer.json` at BOTH its root and its `tokenizer/`
        # subdirectory -- byte-identical, same sha256 -- but only the subdirectory carries
        # `tokenizer_config.json`. Loading the root therefore reported cls/sep/mask/pad as all
        # None, and a port built against that fixture would have handled a checkpoint with no
        # special tokens (which does not exist) while missing the real ids: multilingual reuses
        # `<bos>` as CLS and `<eos>` as SEP, which nothing about the tokenizer itself reveals.
        directory = os.path.join(root, "tokenizer")
        if not os.path.isfile(os.path.join(directory, "tokenizer.json")):
            found = [os.path.join(d, "tokenizer.json")
                     for d, _subdirs, files in os.walk(root) if "tokenizer.json" in files]
            if not found:
                out[name] = {"skipped": "no tokenizer.json under %s" % root}
                continue
            # A TOTAL order: `key=len` alone ties on equal-length candidates and the winner
            # then depends on filesystem walk order -- which decides the tokenizer directory, and
            # therefore every recorded id in this family. That is the same class of bug the
            # comment above describes having been hit once already.
            directory = os.path.dirname(sorted(found, key=lambda path: (len(path), path))[0])
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(directory)
        raw = json.load(open(os.path.join(directory, "tokenizer.json"), encoding="utf-8"))
        out[name] = {
            "identity": {
                "tokenizer_dir": os.path.relpath(directory, rig),
                "model_type": raw["model"]["type"],
                "vocab_size": len(raw["model"].get("vocab", {})),
                "merges": len(raw["model"].get("merges", [])),
                "pre_tokenizer": (raw.get("pre_tokenizer") or {}).get("type"),
                "normalizer": (raw.get("normalizer") or {}).get("type"),
                "unk_token": raw["model"].get("unk_token"),
                "added_tokens": len(raw.get("added_tokens") or []),
                # The english checkpoint keeps 88 of its added tokens OUT of `model.vocab`, with
                # ids above the vocabulary's own maximum -- `[MASK]` among them. A port that built
                # its id map from `model.vocab` alone would have no id for masked prediction, so
                # the count is part of the checkpoint's identity rather than a detail.
                "added_tokens_outside_vocab": sum(
                    1 for a in (raw.get("added_tokens") or [])
                    if a["content"] not in raw["model"].get("vocab", {})),
                "byte_fallback": raw["model"].get("byte_fallback"),
                "ignore_merges": raw["model"].get("ignore_merges"),
                "fuse_unk": raw["model"].get("fuse_unk"),
            },
            "special_ids": {
                "cls": tok.cls_token_id, "sep": tok.sep_token_id,
                "mask": tok.mask_token_id, "pad": tok.pad_token_id,
                "mask_token": tok.mask_token,
            },
            # add_special_tokens=False everywhere: `build_sequence` adds [CLS]/[SEP] itself, so the
            # contract a port must match is the bare encoding.
            "corpus": {cid: encode_text(tok, text, add_special_tokens=False)["input_ids"]
                       for cid, text in TOKENIZER_CORPUS},
            # the 48-token cap `build_head` applies, and the same text uncapped, so a port cannot
            # pass by slicing after the fact
            "option_truncation": {
                "text": LONG_OPTION,
                "uncapped": encode_text(tok, " " + LONG_OPTION,
                                        add_special_tokens=False)["input_ids"],
                "capped_48": encode_text(tok, " " + LONG_OPTION, add_special_tokens=False,
                                         truncation=True, max_length=48)["input_ids"],
            },
        }
    # The corpus TEXT, once, beside the per-checkpoint ids. A port needs the inputs as well as the
    # expected outputs, and transcribing 37 hostile strings -- 2,000-character runs, lone
    # surrogates' worth of zero-width marks, RTL overrides -- into a second language by hand is
    # exactly how a parity suite ends up asserting against a corpus that is not the one Python
    # measured. Shared across checkpoints because both encode the same inputs.
    out["corpus_text"] = {cid: text for cid, text in TOKENIZER_CORPUS}
    return out


# Sequence cases chosen to exercise every branch of `build_head`'s budget arithmetic and every
# rendering rule, not to read nicely. `MASKS` is substituted per checkpoint so one case can test
# that each model scrubs ITS OWN mask string: the english checkpoint masks with `[MASK]` and the
# multilingual one with `<mask>`, and a port that hard-codes either lets a caller inject option
# markers into the other.
SEQUENCE_CASES = [
    ("choice-basic", "The customer was billed twice in March.",
     {"t": "choice", "ins": "What should we do?",
      "crit": {"refund": "send the money back", "replace": "ship a new unit"}}, {}),
    ("choice-no-description", "Billed twice.",
     {"t": "choice", "ins": "Approve?", "crit": {"yes": None, "no": ""}}, {}),
    ("choice-falsy-criteria", "Billed twice.",
     {"t": "choice", "ins": "Pick.", "crit": {"zero": 0, "false": False, "none": None}}, {}),
    ("choice-structured-criteria", "Billed twice.",
     {"t": "choice", "ins": "Pick.",
      "crit": {"a": {"desc": "nested", "n": 1}, "b": [1, 2, "x"], "c": 2.5}}, {}),
    ("choice-many-options", "Billed twice.",
     {"t": "choice", "ins": "Pick one of many.",
      "crit": {("opt%02d" % i): ("criterion number %d with some words" % i) for i in range(40)}}, {}),
    ("choice-long-option", "Billed twice.",
     {"t": "choice", "ins": "Pick.",
      "crit": {"short": "ok", "long": " ".join(["verylongcriterion%d" % i for i in range(120)])}}, {}),
    # Two options whose rendered text is identical for the first 48 tokens, so the tokenizer cap
    # collapses them to the SAME span. The marker count still matches the option count, so the
    # guard in `Agent._encode_state` passes and nothing downstream can tell the question lost the
    # ability to name them apart (#538) -- only `options_distinct` records it. The difference has
    # to sit past token 48, which means it must be in the LABEL's tail: differing labels put it at
    # token 1 and the collision never happens, which an earlier version of this case got wrong.
    ("choice-colliding-options", "Billed twice.",
     {"t": "choice", "ins": "Pick.",
      "crit": {("prefix " * 60 + "one"): "d", ("prefix " * 60 + "two"): "d"}}, {}),
    ("score-levels", "The reply was polite but slow.",
     {"t": "score", "ins": "Rate the reply.", "crit": ["terrible", "poor", "fine", "good"]}, {}),
    ("score-structured", "The reply was polite but slow.",
     {"t": "score", "ins": "Rate.", "crit": [{"d": 1}, "ok", 3]}, {}),
    ("noul-default", "The invoice is dated March 2nd.",
     {"t": "noul", "ins": "The invoice is from March."}, {}),
    ("noul-criteria", "The invoice is dated March 2nd.",
     {"t": "noul", "ins": "Holds?", "crit": {"false": "no it does not", "true": "yes it does"}}, {}),
    ("noul-custom-labels", "The invoice is dated March 2nd.",
     {"t": "noul", "ins": "Holds?", "labels": {"false": "nope", "true": "yep"}}, {}),
    ("mask-in-instruction", "Billed twice.",
     {"t": "choice", "ins": "Pick MASKS one MASKS now", "crit": {"a": "x", "b": "y"}}, {}),
    ("mask-in-option", "Billed twice.",
     {"t": "choice", "ins": "Pick.", "crit": {"a": "x MASKS y", "b": "MASKS"}}, {}),
    ("mask-in-state", "state with MASKS inside it",
     {"t": "choice", "ins": "Pick.", "crit": {"a": "x", "b": "y"}}, {}),
    ("long-instruction", "Billed twice.",
     {"t": "choice", "ins": "instruction words " * 300, "crit": {"a": "x", "b": "y"}}, {}),
    ("long-state", "evidence sentence number one. " * 400,
     {"t": "choice", "ins": "Pick.", "crit": {"a": "x", "b": "y"}}, {}),
    ("long-state-truncate-left", "evidence sentence number one. " * 400,
     {"t": "choice", "ins": "Pick.", "crit": {"a": "x", "b": "y"}}, {"truncate_left": True}),
    ("state-dict", {"order": 1, "items": ["a", "b"], "n": 2.5, "ok": True, "missing": None},
     {"t": "choice", "ins": "Pick.", "crit": {"a": "x", "b": "y"}}, {}),
    ("state-list", [1, "a", {"b": 2}, None, True, 1.5],
     {"t": "choice", "ins": "Pick.", "crit": {"a": "x", "b": "y"}}, {}),
    # `serialize_state` and `render_criterion` both go through `json.dumps`, so a port needs
    # Python's NUMBER formatting, not its own language's. Python writes floats with `repr`
    # (shortest round-trip, scientific outside [1e-4, 1e16) with a two-digit exponent) and
    # integers at arbitrary precision; Java's `Double.toString` disagrees on both the threshold
    # and the spelling, and JDK 17's is not even always shortest. These values make the
    # disagreement a token-id difference instead of a latent one.
    ("state-hostile-numbers",
     {"big": 1e16, "small": 1e-05, "edge": 0.0001, "third": 1.0 / 3.0, "huge": 1e23,
      "whole": 2.0, "negzero": -0.0, "max": 1e308, "denormal": 5e-324,
      "bigint": 123456789012345678901234567890, "negint": -7},
     {"t": "choice", "ins": "Pick.", "crit": {"a": 1e16, "b": 1.0 / 3.0}}, {}),
    ("state-empty", "",
     {"t": "choice", "ins": "Pick.", "crit": {"a": "x", "b": "y"}}, {}),
    ("state-unicode", "\u6211\u4eec\u88ab\u91cd\u590d\u6263\u8d39 \U0001f600 \u0644\u0642\u062f \u062a\u0645",
     {"t": "choice", "ins": "Pick.", "crit": {"a": "\u9000\u6b3e", "b": "\u0627\u0633\u062a\u0631\u062f\u0627\u062f"}}, {}),
    ("option-order-permuted", "Billed twice.",
     {"t": "choice", "ins": "Pick.", "crit": {"a": "x", "b": "y", "c": "z"}},
     {"option_order": [2, 0, 1]}),
    ("tiny-budget", "some state here that will not fit at all",
     {"t": "choice", "ins": "a fairly long instruction that cannot fit either",
      "crit": {"a": "alpha", "b": "beta", "c": "gamma"}},
     {"max_len": 24, "head_max_len": 16}),
    ("head-larger-than-max", "state",
     {"t": "choice", "ins": "Pick.", "crit": {"a": "x", "b": "y"}},
     {"max_len": 12, "head_max_len": 192}),
]


def sequences():
    """`build_sequence` output for every rendering and budget branch, per checkpoint.

    Ids AND markers AND stats: a marker that is off by one still produces a plausible answer, and
    the option-collision counter (`options_distinct`) is invisible from the ids alone.
    """
    import copy
    import math
    import os

    from laya.common import build_sequence

    rig = os.environ.get("LAYA_FIXTURE_CHECKPOINTS",
                         DEFAULT_CHECKPOINT_ROOT)
    out = {}
    for name in ("english", "multilingual"):
        root = os.path.join(rig, name)
        directory = os.path.join(root, "tokenizer")
        if not os.path.isfile(os.path.join(directory, "tokenizer.json")):
            out[name] = {"skipped": "no tokenizer/ under %s" % root}
            continue
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(directory)
        cfg = json.load(open(os.path.join(root, "rl_agent_config.json"), encoding="utf-8"))
        default_max = cfg.get("max_len", 512)
        default_head = cfg.get("head_max_len", 192)
        cases = {}
        for cid, state, question, kwargs in SEQUENCE_CASES:
            q = copy.deepcopy(question)
            st = state
            # one case per checkpoint substitutes that checkpoint's own mask string
            if isinstance(st, str):
                st = st.replace("MASKS", tok.mask_token)
            q["ins"] = q["ins"].replace("MASKS", tok.mask_token)
            if isinstance(q.get("crit"), dict):
                q["crit"] = {k: (v.replace("MASKS", tok.mask_token) if isinstance(v, str) else v)
                             for k, v in q["crit"].items()}
            max_len = kwargs.get("max_len", default_max)
            head_max_len = kwargs.get("head_max_len", default_head)
            ids, markers, stats, trunc = build_sequence(
                tok, st, q, max_len=max_len, head_max_len=head_max_len,
                option_order=kwargs.get("option_order"),
                truncate_left=kwargs.get("truncate_left", False),
                return_stats=True, return_truncation_stats=True)
            cases[cid] = {
                "state": st, "question": q, "max_len": max_len, "head_max_len": head_max_len,
                "option_order": kwargs.get("option_order"),
                "truncate_left": kwargs.get("truncate_left", False),
                "ids": ids, "markers": markers, "stats": stats, "truncation": trunc,
            }
        out[name] = {
            "config": {"max_len": default_max, "head_max_len": default_head,
                       "temperature": cfg.get("temperature"),
                       "temperature_by_options": cfg.get("temperature_by_options"),
                       "encoder": cfg.get("encoder")},
            "special_ids": {"cls": tok.cls_token_id, "sep": tok.sep_token_id,
                            "mask": tok.mask_token_id, "pad": tok.pad_token_id,
                            "mask_token": tok.mask_token},
            "cases": cases,
        }
    return out


def decode_answers():
    """`Agent._decode_answers` output for hostile logit rows, per checkpoint.

    Driven through the REAL method rather than a transcription of it: the expectations have to come
    from the shipped decoder, including its rounding, its argmax tie-breaking and its clamps.

    Logits are synthesised rather than taken from a forward pass so the case list can aim at the
    branches -- every temperature bucket, a tie at the top, a row whose softmax is exactly uniform,
    magnitudes that would overflow a naive `exp`, and the language override -- and so the fixture
    does not need a 1.2 GB graph to regenerate.
    """
    import os

    import numpy as np

    from laya.agent import Agent, QTYPES
    from laya.common import clamp_temperature, resolve_lang_temperatures

    rig = os.environ.get("LAYA_FIXTURE_CHECKPOINTS",
                         DEFAULT_CHECKPOINT_ROOT)

    def row(values):
        return np.asarray(values, dtype=np.float32)

    # (id, question, option_order, lang, logits)
    cases = [
        ("choice-2", {"t": "choice", "ins": "i", "crit": {"a": "x", "b": "y"}},
         None, None, [2.0, 1.0]),
        ("choice-2-tied", {"t": "choice", "ins": "i", "crit": {"a": "x", "b": "y"}},
         None, None, [1.0, 1.0]),
        ("choice-4", {"t": "choice", "ins": "i",
                      "crit": {"a": "1", "b": "2", "c": "3", "d": "4"}},
         None, None, [0.5, 2.5, -1.0, 2.5]),
        ("choice-4-permuted", {"t": "choice", "ins": "i",
                               "crit": {"a": "1", "b": "2", "c": "3", "d": "4"}},
         [2, 0, 3, 1], None, [0.5, 2.5, -1.0, 2.5]),
        ("choice-7", {"t": "choice", "ins": "i",
                      "crit": {("o%d" % i): str(i) for i in range(7)}},
         None, None, [0.1 * i for i in range(7)]),
        ("choice-12", {"t": "choice", "ins": "i",
                       "crit": {("o%d" % i): str(i) for i in range(12)}},
         None, None, [(-1.0) ** i * i * 0.3 for i in range(12)]),
        ("choice-20-uniform", {"t": "choice", "ins": "i",
                               "crit": {("o%d" % i): str(i) for i in range(20)}},
         None, None, [0.0] * 20),
        ("choice-huge-magnitude", {"t": "choice", "ins": "i",
                                   "crit": {"a": "1", "b": "2", "c": "3"}},
         None, None, [700.0, 699.0, -700.0]),
        ("choice-tiny-spread", {"t": "choice", "ins": "i", "crit": {"a": "1", "b": "2"}},
         None, None, [1.0, 1.0 + 1e-7]),
        ("choice-lang-override", {"t": "choice", "ins": "i", "crit": {"a": "1", "b": "2"}},
         None, "zh-Hans", [2.0, 1.0]),
        ("choice-lang-override-prefix", {"t": "choice", "ins": "i", "crit": {"a": "1", "b": "2"}},
         None, "ZH", [2.0, 1.0]),
        ("choice-lang-unknown", {"t": "choice", "ins": "i", "crit": {"a": "1", "b": "2"}},
         None, "xx", [2.0, 1.0]),
        ("score-3", {"t": "score", "ins": "i", "crit": ["bad", "ok", "good"]},
         None, None, [0.2, 1.4, 0.9]),
        ("score-6", {"t": "score", "ins": "i", "crit": [str(i) for i in range(6)]},
         None, None, [0.0, 1.0, 2.0, 1.0, 0.0, -1.0]),
        ("score-structured-legend", {"t": "score", "ins": "i", "crit": [{"d": 1}, "ok", 3]},
         None, None, [0.4, 0.4, 0.4]),
        ("score-permuted", {"t": "score", "ins": "i", "crit": ["bad", "ok", "good"]},
         [1, 2, 0], None, [0.2, 1.4, 0.9]),
        ("noul-true", {"t": "noul", "ins": "i"}, None, None, [0.3, 1.9]),
        ("noul-false", {"t": "noul", "ins": "i"}, None, None, [2.4, 0.1]),
        ("noul-balanced", {"t": "noul", "ins": "i"}, None, None, [1.0, 1.0]),
        ("noul-labels", {"t": "noul", "ins": "i",
                         "labels": {"false": "nope", "true": "yep"}}, None, None, [0.3, 1.9]),
    ]

    out = {}
    for name in ("english", "multilingual"):
        path = os.path.join(rig, name, "rl_agent_config.json")
        if not os.path.isfile(path):
            out[name] = {"skipped": "no rl_agent_config.json for %s" % name}
            continue
        cfg = json.load(open(path, encoding="utf-8"))
        # Clamped exactly as the runtime clamps: `choice:11+` ships at 0.1006 on one checkpoint,
        # a ~10x sharpener, and a port that applied the raw value would publish a coin flip as a
        # certainty. The fixture therefore records the CLAMPED table the decoder actually uses.
        temperature = [clamp_temperature(t) for t in cfg.get("temperature", [1.0, 1.0, 1.0])]
        by_options = {k: clamp_temperature(v)
                      for k, v in (cfg.get("temperature_by_options") or {}).items()}
        # Neither shipped checkpoint sets `lang_temperatures`, so the override branch would never
        # be exercised by their configs. One is supplied here, through the same resolver the
        # runtime uses, so a port cannot skip the branch and still pass.
        lang_raw = {"zh": {"temperature": [2.0, 1.5, 3.0],
                           "temperature_by_options": {"choice:2": 2.5}}}
        lang_temperatures = resolve_lang_temperatures(lang_raw, temperature)

        shim = Agent.__new__(Agent)
        shim.temperature = temperature
        shim.temperature_by_options = by_options
        shim.lang_temperatures = lang_temperatures
        shim.binning_map = None

        recorded = {}
        for cid, question, option_order, lang, logits in cases:
            k = len(logits)
            q = dict(question)
            if option_order is not None:
                q["option_order"] = option_order
            items = [{"markers": list(range(k))}]
            # a wider logits block than k, so a port that forgets to slice to k columns is caught
            block_width = k + 3
            padded = row(list(logits) + [99.0] * 3).reshape(1, block_width)
            act = row([0.25, -0.5]).reshape(1, 2)
            answers = Agent._decode_answers(shim, padded, act, items, [cid], {cid: q}, 0, lang)
            recorded[cid] = {
                "question": question, "option_order": option_order, "lang": lang,
                "logits": [float(x) for x in logits], "logits_block_width": block_width,
                "act": [0.25, -0.5], "answer": answers[cid],
            }
        out[name] = {
            "config": {"temperature": temperature, "temperature_by_options": by_options,
                       "lang_temperatures_raw": lang_raw},
            "qtypes": QTYPES,
            "cases": recorded,
        }
    return out


#: `option_order` values the reference refuses. Only integer arrays: that is all a Java caller can
#: pass, so the reference's refusals of floats, bools and non-sequences have no counterpart.
_ORDER_REFUSALS = [
    ("short", {"type": "choice", "instructions": "i", "criteria": ["a", "b", "c"]}, [1, 0]),
    ("long", {"type": "choice", "instructions": "i", "criteria": ["a", "b"]}, [0, 1, 2]),
    ("empty", {"type": "choice", "instructions": "i", "criteria": ["a", "b"]}, []),
    ("repeated", {"type": "choice", "instructions": "i", "criteria": ["a", "b", "c"]}, [0, 0, 1]),
    ("out-of-range", {"type": "choice", "instructions": "i", "criteria": ["a", "b"]}, [1, 2]),
    ("negative", {"type": "choice", "instructions": "i", "criteria": ["a", "b"]}, [-1, 0]),
    ("score", {"type": "score", "instructions": "i", "criteria": ["low", "high"]}, [0]),
    ("noul", {"type": "noul", "instructions": "i"}, [0, 1, 2]),
]

#: (case id, qid, state, definition, option_order, head_max_len, slot-ordered logits)
_ORDER_CASES = [
    ("choice", "intent", "Billed twice.",
     {"type": "choice", "instructions": "Pick.",
      "criteria": {"billing": "money", "technical": "a fault", "sales": "a purchase"}},
     [2, 0, 1], 192, [2.0, 0.5, -1.0]),
    ("choice-identity", "intent", "Billed twice.",
     {"type": "choice", "instructions": "Pick.",
      "criteria": {"billing": "money", "technical": "a fault", "sales": "a purchase"}},
     [0, 1, 2], 192, [2.0, 0.5, -1.0]),
    ("choice-tie", "intent", "s",
     {"type": "choice", "instructions": "Pick.", "criteria": {"a": "x", "b": "y", "c": "z"}},
     [2, 1, 0], 192, [1.5, 0.0, 1.5]),
    ("choice-cut-options", "intent", "some state",
     {"type": "choice", "instructions": "Pick the closest.",
      "criteria": {"a": "alpha " * 12, "b": "bravo " * 3, "c": "charlie " * 9}},
     [1, 2, 0], 64, [0.25, 1.75, -0.5]),
    ("choice-list-state", "intent", ["hello", "charge me once"],
     {"type": "choice", "instructions": "Pick.", "criteria": {"a": "x", "b": "y"}},
     [1, 0], 192, [3.0, -1.0]),
    ("score", "severity", "It is on fire.",
     {"type": "score", "instructions": "How bad?", "criteria": ["fine", "annoying", "broken"]},
     [1, 2, 0], 192, [0.2, 1.4, 0.9]),
    ("noul", "urgent", "Now please.",
     {"type": "noul", "instructions": "Is it urgent?"},
     [1, 0], 192, [1.9, 0.3]),
]


def option_order():
    """Question-level `option_order`: what is refused, what is encoded and what comes back.

    Model-free: the tokenizer is one id per UTF-8 byte, the numbering of Java's `TinyCheckpoint`,
    and the logits are chosen here, so the whole path round the model is recorded without one.
    """
    import numpy as np

    from laya.agent import Agent
    from laya.common import build_sequence

    class ByteTokenizer:
        cls_token_id, sep_token_id, mask_token_id = 243, 244, 245
        mask_token = "[MASK]"

        def __call__(self, text, truncation=False, max_length=None, **kwargs):
            # TinyCheckpoint skips the bytes UTF-8 never produces: C0, C1 and F5 upwards.
            ids = [b if b < 0xC0 else b - 2 for b in text.encode("utf-8")]
            return {"input_ids": ids[:max_length] if truncation else ids}

    tok = ByteTokenizer()
    refusals = []
    for cid, definition, order in _ORDER_REFUSALS:
        try:
            Agent._check_question("q", dict(definition, option_order=order))
        except ValueError as exc:
            refusals.append({"id": cid, "question": definition, "option_order": order,
                             "error": str(exc)})
        else:
            raise AssertionError("option_order case %s was not refused" % cid)

    shim = Agent.__new__(Agent)
    shim.temperature = [1.0, 1.0, 1.0]
    shim.temperature_by_options = {}
    shim.lang_temperatures = {}
    shim.binning_map = None

    max_len = 512
    act_logits = [0.25, -0.5]
    # The decoder takes probabilities: both backends softmax `act_logits` before calling it.
    act = np.exp(np.asarray([act_logits], dtype=np.float32))
    act /= act.sum(axis=1, keepdims=True)
    cases = []
    for cid, qid, state, definition, order, head_max_len, logits in _ORDER_CASES:
        qdef = dict(definition, option_order=order)
        Agent._check_question(qid, qdef)
        q = Agent._to_internal(qdef)
        ids, markers = build_sequence(tok, state, q, max_len, head_max_len, option_order=order,
                                      truncate_left=isinstance(state, list))[:2]
        answer = Agent._decode_answers(
            shim, np.asarray([logits], dtype=np.float32),
            act, [{"markers": markers}], [qid],
            {qid: q}, 0, None)[qid]
        cases.append({"id": cid, "qid": qid, "state": state, "question": definition,
                      "option_order": order, "max_len": max_len, "head_max_len": head_max_len,
                      "logits": logits, "act_logits": act_logits, "ids": ids, "markers": markers,
                      "answer": answer})
    return {"refusals": refusals, "cases": cases}


def lang_temperatures():
    """`resolve_lang_temperatures` accept/refuse expectations, model-free.

    Python computes `tbo_raw = cfg.get("temperature_by_options") or {}`, so every Python-falsy value
    (`None`, `False`, `0`, `0.0`, `-0.0`, `""`, `[]`, `{}`) resolves to an empty map while any
    truthy non-mapping (`[1]`, `"x"`, `1`, `1.5`, `True`) is refused with `ValueError`.
    """
    import warnings

    from laya.common import resolve_lang_temperatures

    base_temperature = [1.5, 2.0, 2.5]
    inputs = [
        ("tbo-null", {"de": {"temperature_by_options": None}}),
        ("tbo-empty-dict", {"de": {"temperature_by_options": {}}}),
        ("tbo-empty-list", {"de": {"temperature_by_options": []}}),
        ("tbo-zero-int", {"de": {"temperature_by_options": 0}}),
        ("tbo-zero-float", {"de": {"temperature_by_options": 0.0}}),
        ("tbo-neg-zero-float", {"de": {"temperature_by_options": -0.0}}),
        ("tbo-empty-string", {"de": {"temperature_by_options": ""}}),
        ("tbo-false", {"de": {"temperature_by_options": False}}),
        ("tbo-mapping", {"zh-Hans": {"temperature": [2.0, 1.5, 3.0],
                                     "temperature_by_options": {"choice:2": 2.5}}}),
        ("tbo-nonempty-list", {"de": {"temperature_by_options": [1]}}),
        ("tbo-nonempty-string", {"de": {"temperature_by_options": "x"}}),
        ("tbo-nonzero-int", {"de": {"temperature_by_options": 1}}),
        ("tbo-nonzero-float", {"de": {"temperature_by_options": 1.5}}),
        ("tbo-true", {"de": {"temperature_by_options": True}}),
        # String temperature parsing follows Python's `float(s)`, not Java's `Double.parseDouble`.
        ("str-java-only-rejected", {"de": {
            "temperature": ["2.0f", "2.0d", "3.5D"],
            "temperature_by_options": {"choice:2": "0x1.8p+0", "choice:3-5": "2.0F"},
        }}),
        ("str-python-underscores-and-unicode", {"de": {
            "temperature": ["1_2", "2.5_0", "\u00a02.5\u00a0"],
            "temperature_by_options": {
                "choice:2": "\u0662.\u0665",
                "choice:3-5": "\u20072.5",
                "choice:6-10": "\u3000 2.5",
                "choice:11+": "2.5e0_1",
            },
        }}),
        ("str-special-floats-and-overflow", {"de": {
            "temperature": ["inf", "-inf", "nan"],
            "temperature_by_options": {
                "choice:2": "Infinity",
                "choice:3-5": "1e999",
                "choice:6-10": "1e-999",
                "choice:11+": 10 ** 400,
            },
        }}),
        ("str-whitespace-signs-dots", {"de": {
            "temperature": [" 2.5 ", "\t2.5\n", "+2.5"],
            "temperature_by_options": {
                "choice:2": ".5",
                "choice:3-5": "5.",
                "choice:6-10": "-2.5",
            },
        }}),
        ("str-malformed-rejected", {"de": {
            "temperature": ["1__2", "_12", "12_"],
            "temperature_by_options": {
                "choice:2": "",
                "choice:3-5": "   ",
                "choice:6-10": "\u0661\u066b\u0665",
                "choice:11+": "\u001c2.5",
            },
        }}),
        ("entry-list", {"de": [1.0]}),
        ("entry-string", {"zh-Hans": "nope"}),
        ("entry-int", {"de": 1}),
        ("entry-float", {"it's": 1.5}),
        ("entry-bool", {"de": True}),
        ("temperature-int", {"de": {"temperature": 2}}),
        ("temperature-string", {"de": {"temperature": "123"}}),
        ("temperature-short", {"de": {"temperature": [1.0, 2.5]}}),
        ("temperature-mapping", {"de": {"temperature": {"a": None, "b": True}}}),
        ("rejected-values", {"de-AT": {"temperature": [True, 99, 0.01],
                                       "temperature_by_options": {"choice:2": None, "noul:2": [2],
                                                                  "score:2": 1.25, "x:2": 7.5}}}),
        ("rejected-inherited", {"de": {"temperature_by_options": {"choice:2": False}}}),
    ]

    cases = []
    for cid, raw in inputs:
        entry = {"id": cid, "base_temperature": base_temperature, "raw": raw}
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                entry["resolved"] = resolve_lang_temperatures(raw, base_temperature)
                entry["accepted"] = True
            except ValueError as exc:
                entry["accepted"] = False
                entry["error"] = str(exc)
        entry["warnings"] = [str(w.message) for w in caught]
        cases.append(entry)
    return {"cases": cases, "at_open": _lang_temperatures_at_open()}


def _lang_temperatures_at_open():
    """`ONNXAgent(lang_temperatures=...)`: the argument is the only source of overrides, so a
    `lang_temperatures` key in the checkpoint's config is not read at all."""
    import tempfile
    from unittest import mock

    import onnxruntime
    from transformers import AutoTokenizer

    from laya.onnx_agent import ONNXAgent

    base = {"temperature": [1.5, 2.0, 2.5]}
    with_table = dict(base, lang_temperatures={"de": {"temperature": [3.0, 3.0, 3.0]}})
    broken_table = dict(base, lang_temperatures={"de": {"temperature": 2}})
    inputs = [
        ("replaces", with_table, {"fr-CA": {"temperature": [2.0, 2.0, 2.0]}}),
        ("empty-clears", with_table, {}),
        ("inherits", base, {"de": None}),
        ("broken-table-unread", broken_table, {"fr": {}}),
        ("refused", base, {"fr": {"temperature": [1.0]}}),
        ("key-ignored", with_table, None),
        ("broken-key-ignored", broken_table, None),
    ]
    cases = []
    with tempfile.TemporaryDirectory() as root:
        graph = os.path.join(root, "laya.onnx")
        open(graph, "wb").close()
        for cid, config, argument in inputs:
            with open(os.path.join(root, "rl_agent_config.json"), "w", encoding="utf-8") as handle:
                json.dump(config, handle)
            entry = {"id": cid, "config": json.dumps(config), "argument": argument}
            with mock.patch.object(onnxruntime, "InferenceSession"), \
                    mock.patch.object(AutoTokenizer, "from_pretrained"):
                try:
                    agent = ONNXAgent(root, onnx_path=graph, lang_temperatures=argument)
                    entry["resolved"] = agent.lang_temperatures
                except ValueError as exc:
                    entry["error"] = str(exc)
            cases.append(entry)
    return cases


# Strings `repr` is asked for, chosen for the rule each one exercises rather than for realism:
# quote selection in all four combinations, the letter escapes, the three widths of numeric escape,
# and the printable non-ASCII that CPython deliberately does NOT escape.
_REPR_CASES = [
    "", "english", "multilingual", "pt", "typed_decisions",
    "it's here", 'say "hi"', 'both \' and "', "'", '"', "'\"",
    "line\nbreak", "tab\there", "carriage\rreturn", "back\\slash", "bell\a", "null\0",
    "caf\u00e9", "\u4e2d\u6587", "\U0001f600", "\U00011f00",          # printable, left alone
    "a\u00a0b", "a\u00adb", "a\u200bb", "a\u2028b", "a\u0085b",       # unprintable, escaped
    "a\ufeffb", "a\u202eb", "a\ue000b", "a\u0378b", "a\x7fb",
    "a\u0301b",                                                      # a combining mark IS printable
    "Nao consigo entrar na minha conta e a senha nao funciona",
    "Ich kann mich nicht in mein Konto einloggen und das Passwort",
    "MON LA EST COM DES",
    "mixed \u00a0 and \u200b and 'quotes' in one line",
]

# Fractions whose percentage lands on a halfway value, plus ordinary ones. A share of one letter in
# eight is exactly 12.5%, which is where half-up and half-even part company.
_PERCENT_CASES = [
    0.0, 1.0, 0.005, 0.015, 0.025, 0.045, 0.125, 0.135, 0.205, 0.5, 0.625,
    0.0312, 0.0313, 0.1, 0.2222, 0.2941, 0.3333, 0.4, 0.6667, 0.7778, 0.9999,
    1.0 / 3.0, 2.0 / 3.0, 1.0 / 8.0, 3.0 / 8.0, 5.0 / 8.0, 7.0 / 8.0, 1.0 / 16.0,
]


def _repr_digest():
    """One sha256 over `repr` of every code point, so the escape rule is proven exhaustively.

    The hostile list above covers the rules a reader can name. This covers the ones nobody
    enumerated: 148,998 of Unicode's code points are printable and the rest are not, and the
    boundary between them moves with the Unicode version.
    """
    import hashlib

    digest = hashlib.sha256()
    for cp in range(0x110000):
        if 0xD800 <= cp <= 0xDFFF:
            continue
        digest.update(repr("a" + chr(cp) + "b").encode("utf-8"))
    return digest.hexdigest()


def load_checks():
    """What `ONNXAgent` refuses and warns about while it reads `rl_agent_config.json`.

    The real constructor runs over a config-only directory, with the graph session and the
    tokenizer stubbed out, so the texts and their order are the constructor's own. Only the
    unreachable-bucket and language-override warnings are recorded: the ports print no warning
    for the checkpoint's own clamped temperatures.
    """
    import tempfile
    import warnings
    from unittest import mock

    import onnxruntime
    from transformers import AutoTokenizer

    from laya.onnx_agent import ONNXAgent

    short = [1.0]
    configs = [
        ("layout-absent", {}),
        ("layout-sequential", {"option_layout": "sequential"}),
        ("layout-parallel", {"option_layout": "parallel"}),
        ("layout-capitalised", {"option_layout": "Parallel"}),
        ("layout-misspelled", {"option_layout": "paralel"}),
        ("layout-padded", {"option_layout": " sequential"}),
        ("layout-empty", {"option_layout": ""}),
        ("layout-quote", {"option_layout": "it's"}),
        ("layout-null", {"option_layout": None}),
        ("layout-true", {"option_layout": True}),
        ("layout-int", {"option_layout": 1}),
        ("layout-float", {"option_layout": 1e20}),
        ("layout-list", {"option_layout": ["parallel", None]}),
        ("layout-mapping", {"option_layout": {"a": 1.5}}),
        ("layout-before-temperature", {"option_layout": "parallel", "temperature": short}),
        ("buckets-reachable", {"temperature_by_options": {"choice:2": 1.5, "noul:11+": 2.0}}),
        ("buckets-checkpoint", {"temperature_by_options": {
            "choise:3-5": 1.5, "": 1.0, "choice:2": 1.0, "it's": 99, "Score:2": 1.0,
            "\U0001f600": 1.0, "\uff5a": 1.0}}),
        ("buckets-languages", {"temperature_by_options": {"a:2": 1.0}, "lang_temperatures": {
            "zh-Hans": {"temperature_by_options": {"z:2": 1.0, "b:2": True}},
            "de": {"temperature_by_options": {"choice:2": 1.0}},
            "it's": {"temperature": [1, 1, 1], "temperature_by_options": {"c:2": 1.0}}}}),
        ("buckets-before-language-error", {"temperature_by_options": {"a:2": 1.0},
                                           "lang_temperatures": {
            "de": {"temperature_by_options": {"b:2": 1.0}},
            "fr": {"temperature": 2, "temperature_by_options": {"c:2": 1.0}}}}),
    ]

    cases = []
    with tempfile.TemporaryDirectory() as root:
        graph = os.path.join(root, "laya.onnx")
        open(graph, "wb").close()
        for cid, config in configs:
            with open(os.path.join(root, "rl_agent_config.json"), "w", encoding="utf-8") as handle:
                json.dump(config, handle)
            entry = {"id": cid, "config": json.dumps(config), "error": None}
            with mock.patch.object(onnxruntime, "InferenceSession"), \
                    mock.patch.object(AutoTokenizer, "from_pretrained"), \
                    warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                try:
                    ONNXAgent(root, onnx_path=graph,
                              lang_temperatures=config.get("lang_temperatures"))
                except ValueError as exc:
                    entry["error"] = str(exc)
            entry["warnings"] = [str(w.message) for w in caught
                                 if "no question can ask for" in str(w.message)
                                 or "language override" in str(w.message)]
            cases.append(entry)
    return {"cases": cases}


def python_json():
    """CPython's `json.dumps(ensure_ascii=False)` and `round(v, 4)` on values a port gets wrong.

    Needs no checkpoint, so these are the parity tests CI can run without downloading a model.

    Doubles are carried as raw 64-bit patterns rather than as decimal text: the point of the
    fixture is the SPELLING of a double, so round-tripping the operand through a decimal literal
    would lose the very thing being measured.

    **Nothing here may go through libm.** `math.exp`, and `10 ** n` for a large negative n, are C
    library calls, and those are not bit-identical across platforms: this family regenerated
    differently on Linux than on macOS and CI reported the committed copy as stale. Every value is
    now produced by an exact route -- a decimal literal (correctly rounded by strtod), IEEE
    arithmetic, integer division, or a raw bit pattern -- so the file is a property of the seed
    rather than of the machine that ran the generator.
    """
    import random
    import struct

    def bits(value):
        return struct.unpack("<Q", struct.pack("<d", value))[0]

    # Values where Java's own spelling differs from Python's, plus the boundaries of the
    # fixed/scientific switch, the subnormal floor, and both infinities.
    hostile = [0.0, -0.0, 1.0, -1.0, 2.0, 0.5, 1.0 / 3, 2.0 / 3, 0.1, 0.2, 0.3,
               1e-5, 1e-4, 0.0001, 1e15, 1e16, 1e17, 1e23, 1e100, 1e-100, 1e308, 5e-324,
               2.2250738585072014e-308, 1.7976931348623157e308, 9007199254740993.0,
               1e7, 1e-3, 123456789.123456789,
               # pi and e as literals rather than `math.pi` / `math.e`: the constants are
               # identical everywhere, but writing them out keeps this family free of any `math`
               # reference at all, which is the rule the docstring states.
               3.141592653589793, 2.718281828459045,
               float("inf"), float("-inf"), float("nan")]
    rng = random.Random(1091)
    doubles = list(hostile)
    # Enough random draws to cover the exponent range and the raw bit patterns, kept small enough
    # that the committed file stays reviewable: the hostile list above is what actually
    # discriminates a wrong implementation, and these are the sweep behind it.
    #
    # `random()` is exact -- it scales Mersenne Twister integers by a power of two -- and a raw bit
    # pattern is exact by construction and reaches the subnormals, the infinities and the NaNs that
    # arithmetic would not. The previous version multiplied by `10 ** rng.randint(-320, 300)`,
    # which is a libm `pow`, and that is what made this file machine-dependent.
    for _ in range(500):
        kind = rng.randrange(3)
        if kind == 0:
            doubles.append(rng.random())
        elif kind == 1:
            doubles.append(-rng.random())
        else:
            doubles.append(struct.unpack("<d", struct.pack("<Q", rng.getrandbits(64)))[0])

    quote, back, newline, tab = chr(34), chr(92), chr(10), chr(9)
    structured = [
        {"b": 1, "a": 2, "z": [1, "x", None, True, 2.5]},
        {"nested": {"k": {"deep": [1.5, -0.0]}}},
        ["a", "b" + quote + "c", "d" + back + "e", "f" + newline + "g" + tab + "h",
         chr(0) + chr(31) + chr(1), chr(0x2028) + chr(0x2029), "/",
         chr(0xE9) + chr(0x4E2D) + chr(0x1F600)],
        {chr(0x4E2D) + chr(0x6587): chr(0x503C), "emoji " + chr(0x1F600): [1e16, 1e-05]},
        "a plain string", 123456789012345678901234567890, -7, True, None, [], {},
    ]

    # Rounding: probability-shaped values, and the exactly-representable halfway values a half-up
    # implementation gets wrong. Both groups are kept separate so a failure says which kind broke.
    #
    # The distributions are built by integer division rather than by an actual softmax: `math.exp`
    # is libm and would make the committed file machine-dependent. `weight / total` is one
    # correctly-rounded IEEE division of two exact integers, so it is identical everywhere, and it
    # still produces the normalised, unevenly-spread values a softmax produces -- which is all the
    # rounding rule cares about.
    rounding = {"distribution": [], "halfway": [], "uniform": []}
    for _ in range(100):
        k = rng.randint(2, 20)
        weights = [rng.getrandbits(20) + 1 for _ in range(k)]
        total = sum(weights)
        rounding["distribution"].extend(weight / total for weight in weights)
    # Every 53rd step rather than every 7th: the step size does not matter, only that the values
    # are exact halves at the fourth decimal, and roughly a fifth of them discriminate half-up from
    # half-even -- which is ample at this size.
    rounding["halfway"] = [i / 20000.0 for i in range(0, 20000, 53)]
    rounding["uniform"] = [rng.random() for _ in range(300)]

    def encode_repr_value(v):
        if isinstance(v, float):
            if v != v:
                return {"$float": "nan"}
            if v == float("inf"):
                return {"$float": "inf"}
            if v == float("-inf"):
                return {"$float": "-inf"}
            return v
        if isinstance(v, list):
            return [encode_repr_value(item) for item in v]
        if isinstance(v, dict):
            return {k: encode_repr_value(val) for k, val in v.items()}
        return v

    repr_corpus = [
        None,
        True,
        False,
        0,
        -7,
        42,
        9223372036854775807,
        -9223372036854775808,
        123456789012345678901234567890,
        0.0,
        -0.0,
        0.1,
        0.2,
        0.3,
        1e16,
        1e-5,
        0.0001,
        1e23,
        float("nan"),
        float("inf"),
        float("-inf"),
        "",
        "plain",
        "single'quote",
        'double"quote',
        "both'and\"quotes",
        "back\\slash",
        "line1\nline2\r\t",
        "\x00\x07\x1f\x7f\u00a0",
        "caf\u00e9 \u4e2d\u6587 \U0001f600",
        [],
        {},
        [1, "two", 3.0, True, False, None],
        {"a": "b"},
        {"b": 1, "a": 2, "z": [1, "x'y", 'p"q', None, True, 2.5, 1e16, 1e-5]},
        {"nested": {"k": {"deep": [[], {}, 0.1, -0.0, float("nan"), float("inf"), float("-inf"),
                                   123456789012345678901234567890]}}},
        {"caf\u00e9": "\u4e2d\u6587", "ctrl\n\x00": ["a\\b", "c'd"]},
    ]

    return {
        "doubles": [{"bits": bits(v), "repr": json.dumps(v)} for v in doubles],
        "structured": [{"value": v, "dumps": json.dumps(v, ensure_ascii=False)}
                       for v in structured],
        "repr_values": [{"value": encode_repr_value(v), "repr": repr(v)} for v in repr_corpus],
        "round4": {name: [{"bits": bits(v), "r4": round(v, 4)} for v in values]
                   for name, values in rounding.items()},
        # `repr` and `%.0f` are the two formats the ROUTER's reason strings are built from, and
        # both are places Java differs by default: `String.format("%.0f", 12.5)` rounds halves UP
        # where CPython rounds to even, and an ASCII-only escape check leaves U+00A0 raw. One of
        # the reasons interpolates a slice of the caller's own text, so neither is theoretical.
        "repr_strings": [[value, repr(value)] for value in _REPR_CASES],
        "repr_digest": _repr_digest(),
        "percent0": [[fraction, "%.0f" % (100.0 * fraction)] for fraction in _PERCENT_CASES],
    }


def json_numbers():
    """CPython's `json.loads` accept/refuse outcomes and parsed values for number literals.

    Needs no checkpoint. Covers the JSON number grammar
    (`-?(0|[1-9][0-9]*)(\\.[0-9]+)?([eE][-+]?[0-9]+)?`) and CPython's 4,300-digit integer limit
    (`sys.get_int_max_str_digits()`), which counts digits only and excludes the leading sign.
    """
    import struct

    def describe(value):
        if isinstance(value, int) and not isinstance(value, bool):
            return {"type": "int", "value": str(value)}
        if isinstance(value, float):
            return {"type": "float", "bits": struct.unpack("<Q", struct.pack("<d", value))[0]}
        if isinstance(value, list):
            return {"type": "list", "items": [describe(item) for item in value]}
        raise AssertionError("unexpected parsed type: %r" % (type(value),))

    inputs = [
        # Accepted edge cases
        "0",
        "-0",
        "0.0",
        "-0.0",
        "0.5",
        "-42",
        "1e5",
        "1E-5",
        "1.5e+3",
        "[0,1]",
        "9223372036854775807",
        "-9223372036854775808",
        "9223372036854775808",
        "-9223372036854775809",
        "1" + "0" * 4299,
        "-1" + "0" * 4299,
        # Refused grammar violations and digit-cap overruns
        "01",
        "-01",
        "00",
        "[01]",
        "+0.5",
        ".5",
        "-.5",
        "0.",
        "1.e5",
        "1e",
        "-",
        "--1",
        "1e+",
        "1e-",
        "1e+-1",
        "1.2.3",
        "1" + "0" * 4300,
        "-1" + "0" * 4300,
    ]

    cases = []
    for text in inputs:
        try:
            parsed = json.loads(text)
        except ValueError as exc:
            cases.append({
                "input": text,
                "accepted": False,
                "error": type(exc).__name__,
            })
        else:
            cases.append({
                "input": text,
                "accepted": True,
                "parsed": describe(parsed),
            })

    return {"cases": cases}


# States and questions for the model-backed golden. Public question schema, because this one goes
# through `ONNXAgent.predict` rather than straight into `build_sequence`.
PREDICT_CASES = [
    ("billing-mixed", "We were billed twice for March and want a refund today.", None, {
        "intent": {"type": "choice", "instructions": "What does the customer want?",
                   "criteria": {"refund": "money back for a duplicate charge",
                                "replace": "a replacement unit", "info": "an explanation only"}},
        "urgency": {"type": "score", "instructions": "How urgent is this?",
                    "criteria": ["not urgent", "somewhat", "urgent", "critical"]},
        "duplicate": {"type": "noul", "instructions": "The customer was charged more than once."},
    }),
    ("cjk", "\u6211\u4eec\u4e09\u6708\u4efd\u88ab\u91cd\u590d\u6263\u8d39\u4e86\u4e24\u6b21\uff0c\u8bf7\u4eca\u5929\u9000\u8fd8\u3002", "zh", {
        "intent": {"type": "choice", "instructions": "\u5ba2\u6237\u60f3\u8981\u4ec0\u4e48\uff1f",
                   "criteria": {"refund": "\u9000\u6b3e", "replace": "\u66f4\u6362"}},
        "holds": {"type": "noul", "instructions": "\u5ba2\u6237\u88ab\u91cd\u590d\u6263\u8d39\u3002"},
    }),
    ("many-options", "The reply was polite but arrived nine days late.", None, {
        "grade": {"type": "choice", "instructions": "Grade the reply.",
                  "criteria": {("g%02d" % i): ("grade band number %d" % i) for i in range(14)}},
    }),
    ("structured-state", {"order": 1182, "items": ["widget", "case"], "charged": 2,
                          "currency": "NGN", "note": None}, None, {
        "double": {"type": "noul", "instructions": "This order was charged twice."},
        "band": {"type": "score", "instructions": "Rate the severity.",
                 "criteria": [{"d": "none"}, "minor", 3]},
    }),
    ("long-state", "evidence sentence number one about the duplicate charge. " * 120, None, {
        "intent": {"type": "choice", "instructions": "What should we do?",
                   "criteria": {"refund": "send money back", "escalate": "pass to a human"}},
    }),
    ("unicode-mixed", "Refund \u9000\u6b3e \u0627\u0633\u062a\u0631\u062f\u0627\u062f \u0935\u093e\u092a\u0938\u0940 \U0001f600 now!", "ar", {
        "intent": {"type": "choice", "instructions": "Pick one.",
                   "criteria": {"a": "first", "b": "second"}},
    }),
]


def predict_golden():
    """`ONNXAgent.predict` and `predict_batch` output on a real graph, for the end-to-end gate.

    Needs an exported graph, which this repository does not ship, so it records `skipped` when
    `LAYA_ONNX_GRAPH` is unset and the Java test skips in turn. CI exports the checkpoint and
    regenerates this, the way the .NET lane regenerates its goldens, so a Python-side change shows
    up here as drift rather than as silence.

    The numbers are model-derived and therefore platform-sensitive in their last reported digit.
    The Java test compares structure exactly and probabilities within a stated tolerance; it is the
    test's tolerance that is the gate, not byte equality of this file.
    """
    import os

    graph = os.environ.get("LAYA_ONNX_GRAPH")
    model = os.environ.get("LAYA_PREDICT_MODEL", "multilingual")
    rig = os.environ.get("LAYA_FIXTURE_CHECKPOINTS",
                         DEFAULT_CHECKPOINT_ROOT)
    if not graph or not os.path.exists(graph):
        return {"skipped": "set LAYA_ONNX_GRAPH to an exported laya.onnx to record this family"}
    # The graph alone is not enough: a graph exported before the checkpoints are assembled is a
    # real configuration, and there `ONNXAgent` raised `FileNotFoundError: Local model path not
    # found` out of this family and took the whole generator down with it, rather than recording
    # the `skipped` this docstring promises.
    #
    # Guard the two files the loader actually opens, not the directory. `isdir` is not enough:
    # an empty directory passes it and `ONNXAgent` then raises "does not contain
    # 'rl_agent_config.json'" -- the same crash, one line later. Worse, a checkpoint with the
    # config but no local `tokenizer/` passes too, and `ONNXAgent` falls back to
    # `AutoTokenizer.from_pretrained(cfg["encoder"])`: an unpinned network fetch, reported as a
    # pass, in the one generator whose job is to measure the pinned checkpoint. The tokenizer and
    # config families above guard on the file for the same reason.
    #
    # No path in the message on purpose: an absolute LAYA_FIXTURE_CHECKPOINTS would be written
    # into a committed skip marker, which is the trap DEFAULT_CHECKPOINT_ROOT records above.
    checkpoint = os.path.join(rig, model)
    for needed in ("rl_agent_config.json", "tokenizer/tokenizer.json"):
        if not os.path.isfile(os.path.join(checkpoint, *needed.split("/"))):
            return {"skipped": "set LAYA_FIXTURE_CHECKPOINTS to a root whose %s checkpoint has "
                               "%s, to record this family" % (model, needed)}
    from laya.onnx_agent import ONNXAgent
    agent = ONNXAgent(checkpoint, onnx_path=graph)
    single = {}
    for cid, state, lang, questions in PREDICT_CASES:
        result = agent.predict(state, questions, lang=lang)
        single[cid] = {"state": state, "lang": lang, "questions": questions,
                       "model": result["model"], "answers": result["answers"],
                       "usage": result["usage"]}
    batch_states = [c[1] for c in PREDICT_CASES] + ["short one", "another short state", ""]
    batch_questions = {
        "intent": {"type": "choice", "instructions": "What should we do?",
                   "criteria": {"refund": "send money back", "escalate": "pass to a human",
                                "ignore": "no action"}},
        "urgent": {"type": "noul", "instructions": "This needs a human today."},
    }
    batches = []
    for batch_size, sort_by_length in ((None, False), (2, False), (3, True)):
        kwargs = {"sort_by_length": sort_by_length}
        if batch_size is not None:
            kwargs["batch_size"] = batch_size
        results = agent.predict_batch(batch_states, batch_questions, **kwargs)
        batches.append({"batch_size": batch_size, "sort_by_length": sort_by_length,
                        "states": batch_states, "questions": batch_questions,
                        "results": [{"model": r["model"], "answers": r["answers"],
                                     "usage": r["usage"]} for r in results]})
    return {"checkpoint": model, "graph": os.path.basename(graph),
            "single": single, "batch": batches}


# -- the typed-decisions checkpoint ---------------------------------------------------------
#
# `laya-typed-decisions` is fine-tuned from the ENGLISH checkpoint, which is what makes a
# fixture family for it worth its weight. It ships the same `tokenizer.json` byte for byte
# (diffed: identical) and the same `answerdotai/ModernBERT-large` encoder, and nothing in a
# `.onnx` file says which checkpoint traced it. Measured, with the english checkpoint symlinked
# in as `typed-decisions/`: opening it against the typed graph raises nothing and reproduces the
# probabilities recorded below inside the Java test's tolerance -- `off-workflow` answers
# {billing: 0.8967, other: 0.1033}, which is what this file records for the right pairing, because
# the weights are entirely the graph's and the two configs agree on the `choice:2` temperature.
# `model` does not separate them either: the ONNX path reports `laya-rl-agent-onnx` whichever
# checkpoint it opened. Only the multilingual checkpoint fails loudly, and for an unrelated
# reason -- a 235292 token id against a 50368-row embedding, which ONNX Runtime rejects at the
# `node_embedding` Gather.
#
# So the discriminator has to come from `rl_agent_config.json`, and from a narrower part of it
# than it looks: `max_len` 1024 against english's 512, `head_max_len` 256 against 192,
# `model_name` `laya-typed-decisions` against `rl-agent`, and base temperatures
# [1.0148, 1.0374, 1.0575] against [1.6369, 1.2514, 1.9834]. NOT `temperature_by_options`, which
# the two ship identically, every key and every digit, `choice:11+` at 0.1006 included. Those are
# recorded below as `config`, and the Java test asserts them on the shared agent as it opens it,
# so a wrong pairing fails every case rather than being caught by one test among fourteen.
#
# The question ids are read from `laya.router` rather than retyped: an exact id-set match is the
# entire signature `match_typed_decisions_workflow` tests, so a signature change has to move this
# family rather than leave it asserting a workflow name the router no longer returns.

# `invoice_processing` is the one workflow whose TRAINED schema is in this repository, in
# `examples/32_typed_decisions_workflow.py` (dataset `LocalLLaMA/typed-decisions`, config
# `invoice_processing`). It is duplicated here rather than imported because that example has a
# module-level `agent = load("typed-decisions")`, so importing it would download 846 MB and run
# the model; `_typed_questions` below fails the generator if the ids ever stop matching the
# router's signature, which is the drift that would matter.
TYPED_INVOICE_QUESTIONS = {
    "disposition": {
        "type": "choice",
        "instructions": "How should this vendor invoice be dispositioned?",
        "criteria": {
            "approve": "Matches the order and delivery; approve for payment.",
            "hold": "Something needs confirming before payment; hold pending clarification.",
            "manual_review": "A human in finance must review the discrepancy.",
            "reject": "Should not be paid: duplicate, unauthorised or materially wrong.",
        },
    },
    "matches_order": {
        "type": "noul",
        "instructions": "The invoice reconciles with the purchase order and the recorded delivery.",
        "criteria": {
            "false": "There is a discrepancy against the order or the delivery.",
            "true": "Line items, quantities and amounts reconcile.",
        },
    },
    "duplicate": {
        "type": "noul",
        "instructions": "This invoice appears to duplicate an invoice already submitted.",
    },
    "discrepancy_severity": {
        "type": "score",
        "instructions": "How material is any discrepancy between the invoice, the order "
                        "and the delivery?",
        "criteria": [
            "None: everything reconciles.",
            "Trivial: rounding or a cosmetic difference.",
            "Moderate: a real difference worth confirming.",
            "Material: a large or unexplained difference.",
        ],
    },
    "urgency": {
        "type": "score",
        "instructions": "How time-sensitive is processing this invoice?",
        "criteria": [
            "No time pressure; can wait indefinitely.",
            "Routine; handle within the normal queue.",
            "Elevated; should be handled within the same week.",
            "Critical; requires action within the same day.",
        ],
    },
}

# The other three workflows' TRAINED instruction text is not in this repository -- only their id
# signatures are, in `laya.router._TYPED_DECISION_WORKFLOWS`. These schemas therefore carry the
# real ids and instruction text written here, which is stated rather than glossed over: what the
# fixture gates is the forward pass and the routing decision that reaches it, and both are real
# for any schema whose ids match. The text is recorded verbatim in the fixture, so a port renders
# the identical prompt and must reproduce the identical answer.
TYPED_CUSTOMER_SERVICE_QUESTIONS = {
    "action": {
        "type": "choice",
        "instructions": "What should the support team do next?",
        "criteria": {
            "refund": "Return the money and close the ticket.",
            "replace": "Ship a replacement unit.",
            "explain": "Answer the question; nothing to send.",
            "escalate": "Hand to a senior agent.",
        },
    },
    "category": {
        "type": "choice",
        "instructions": "Which queue does this ticket belong in?",
        "criteria": {
            "billing": "Charges, invoices and refunds.",
            "shipping": "Delivery, tracking and damage in transit.",
            "account": "Login, access and account settings.",
        },
    },
    "churn_risk": {
        "type": "score",
        "instructions": "How likely is this customer to leave over this?",
        "criteria": [
            "Not at risk; routine contact.",
            "Mildly annoyed.",
            "Considering alternatives.",
            "Explicitly threatening to cancel.",
        ],
    },
    "needs_human": {
        "type": "noul",
        "instructions": "This ticket needs a human agent rather than an automated reply.",
    },
    "urgency": {
        "type": "score",
        "instructions": "How quickly must this be answered?",
        "criteria": [
            "No time pressure.",
            "Within the normal queue.",
            "Same week.",
            "Same day.",
        ],
    },
}

TYPED_SECURITY_QUESTIONS = {
    "credential_compromise": {
        "type": "noul",
        "instructions": "Credentials belonging to this account were exposed or reused.",
        "criteria": {
            "false": "No sign that a secret left the organisation.",
            "true": "A password, token or key is in the wrong hands.",
        },
    },
    "disposition": {
        "type": "choice",
        "instructions": "How should this alert be dispositioned?",
        "criteria": {
            "close": "Benign; close with no action.",
            "monitor": "Watch for a repeat before acting.",
            "contain": "Isolate the host or revoke the credential now.",
            "escalate": "Wake an incident responder.",
        },
    },
    "severity": {
        "type": "score",
        "instructions": "How severe is the impact if this is real?",
        "criteria": [
            "Informational.",
            "Low: one account, no data.",
            "High: production data or lateral movement.",
            "Critical: active, spreading, or customer data.",
        ],
    },
    "true_positive": {
        "type": "noul",
        "instructions": "This alert describes genuine malicious activity rather than noise.",
    },
    "urgency": {
        "type": "score",
        "instructions": "How quickly must someone respond?",
        "criteria": [
            "No time pressure.",
            "Next business day.",
            "Within the hour.",
            "Immediately.",
        ],
    },
}

TYPED_AGENT_TRACE_QUESTIONS = {
    "action": {
        "type": "choice",
        "instructions": "What should be done with this agent run?",
        "criteria": {
            "accept": "The run did what was asked; accept it.",
            "retry": "Transient failure; run it again.",
            "rollback": "Undo what it changed.",
            "escalate": "A person must look at this.",
        },
    },
    "needs_review": {
        "type": "noul",
        "instructions": "A human should read this trace before the result is used.",
    },
    "outcome": {
        "type": "choice",
        "instructions": "How did the run end?",
        "criteria": {
            "success": "Completed the task.",
            "partial": "Completed some of it.",
            "failure": "Did not complete the task.",
        },
    },
    "risk": {
        "type": "score",
        "instructions": "How much damage could this run's actions have caused?",
        "criteria": [
            "Read-only; no effect.",
            "Reversible writes.",
            "Irreversible writes to internal systems.",
            "Irreversible, customer-visible, or spending money.",
        ],
    },
    "urgency": {
        "type": "score",
        "instructions": "How quickly must this be looked at?",
        "criteria": [
            "No time pressure.",
            "Next business day.",
            "Within the hour.",
            "Immediately.",
        ],
    },
}

# The two states from `examples/32_typed_decisions_workflow.py`: one with a 40% unit-price
# variance against the purchase order, one that reconciles exactly. They are a pair on purpose --
# the same schema on two states that differ only in the numbers is what shows the forward pass is
# reading the state rather than the questions.
TYPED_INVOICE_VARIANCE = {
    "invoice": {
        "id": "INV-2026-8842", "vendor": "Northwind Castings", "currency": "USD",
        "total_usd": 300020.0,
        "lines": [{"sku": "SKU-940", "qty": 1000, "unit_usd": 300.02, "total_usd": 300020.0}],
    },
    "purchase_order": {
        "id": "PO-3392", "total_usd": 214300.0,
        "lines": [{"qty": 1000, "unit_usd": 214.3}],
        "freight_terms": "freight prepaid by vendor, not separately billable",
    },
    "delivery": {"date": "2026-03-18", "received_qty": 1000,
                 "condition": "accepted with exceptions"},
    "payment": {"terms": "net 45", "status": "overdue", "days_until_due": -3},
    "vendor_history": {
        "invoices_12m": 40, "disputes_12m": 0,
        "prior_invoice_ids": ["INV-2026-6633", "INV-2026-9563", "INV-2026-7939"],
    },
}

TYPED_INVOICE_CLEAN = {
    "invoice": {
        "id": "INV-2026-9107", "vendor": "Cedar Freight", "currency": "USD",
        "total_usd": 18450.0,
        "lines": [{"sku": "SKU-221", "qty": 300, "unit_usd": 61.5, "total_usd": 18450.0}],
    },
    "purchase_order": {
        "id": "PO-3477", "total_usd": 18450.0,
        "lines": [{"qty": 300, "unit_usd": 61.5}],
        "freight_terms": "freight prepaid by vendor, not separately billable",
    },
    "delivery": {"date": "2026-03-20", "received_qty": 300, "condition": "accepted in full"},
    "payment": {"terms": "net 30", "status": "current", "days_until_due": 18},
    "vendor_history": {"invoices_12m": 12, "disputes_12m": 0,
                       "prior_invoice_ids": ["INV-2026-7781"]},
}

# 14 options, which is what puts the `choice:11+` temperature bucket in play. This checkpoint
# ships that bucket at 0.1006 -- outside the [0.5, 5] band `laya.common` accepts, so it is clamped
# to 0.5 and the answer is published uncalibrated. A port that reads the bucket and skips the
# clamp sharpens this distribution by ~5x and still returns a plausible-looking argmax, so the
# probabilities here are the only thing that tells the two apart.
TYPED_MANY_OPTION_QUESTIONS = {
    "band": {"type": "choice", "instructions": "Which spend band does this invoice fall in?",
             "criteria": {("band%02d" % i): ("tier number %d" % i) for i in range(14)}},
}

# `max_len` is 1024 here against the english checkpoint's 512, so a state that truncates on one
# does not truncate on the other. This one is long enough to drop tokens at 1024, which is what
# makes `state_tokens_dropped` and `truncated` non-zero rather than decorative.
TYPED_OVER_BUDGET_STATE = ("line item number one, unit price 300.02 against a purchase order at "
                           "214.30, delivery accepted with exceptions. ") * 90

# A score question with SIX levels, which `common.temp_bucket` maps to `score:6-10` -- a bucket
# NEITHER this checkpoint nor the english one it is fine-tuned from ships. Their
# `temperature_by_options` tables are identical, every key and every digit, `choice:11+` at
# 0.10058280825614929 included, so the bucket lookup and the clamp cannot tell the two apart. The
# miss is what makes the fitted `temperature[QTYPE_SCORE]` the scale actually applied here: 1.0374
# on this checkpoint against 1.2514 on english. Without this case every recorded question landed in
# a bucket both files ship, so the fitted triple was asserted in `config` and never once reached a
# forward pass, and `over-budget` was the only case whose NUMBERS could tell the two apart.
TYPED_UNBUCKETED_SCORE_QUESTIONS = {
    "payment_priority": {
        "type": "score",
        "instructions": "How high a priority is settling this invoice this week?",
        "criteria": [
            "No priority; it can wait a quarter.",
            "Low: settle within the month.",
            "Normal: settle on the agreed terms.",
            "Elevated: settle this week.",
            "High: the vendor has threatened to stop shipping.",
            "Critical: the line stops without it.",
        ],
    },
}

# A question set whose ids are NOT a workflow signature. The checkpoint still answers it -- being
# fine-tuned on four schemas does not make it refuse a fifth -- and recording that is what stops
# a port from special-casing the signatures somewhere in the forward pass, where they have no
# business being. Routing is the only place the signature is read.
TYPED_OFF_WORKFLOW_QUESTIONS = {
    "department": {"type": "choice", "instructions": "Which team owns this?",
                   "criteria": {"billing": "charges and refunds", "other": "anything else"}},
}


def _typed_questions(workflow, questions):
    """`questions`, after checking its ids still are `workflow`'s signature.

    The schemas above are literals, and the signatures they have to match live in `laya.router`.
    Nothing else connects the two, so without this the router could gain a question id and this
    family would carry on recording a forward pass under a workflow name
    `match_typed_decisions_workflow` no longer returns -- a fixture that names a routing outcome
    it does not produce, which is worse than no fixture.
    """
    from laya.router import _TYPED_DECISION_WORKFLOWS, match_typed_decisions_workflow

    expected = _TYPED_DECISION_WORKFLOWS[workflow]
    got = match_typed_decisions_workflow(questions)
    if got != workflow:
        raise SystemExit(
            "gen_fixtures: the %s schema's ids are %s, but laya.router's signature is %s "
            "(match_typed_decisions_workflow returned %r)"
            % (workflow, sorted(questions), sorted(expected), got))
    return questions


# (case id, state, lang, workflow or None, questions). `workflow` is recorded so the Java test can
# assert the routing decision and the forward pass on the SAME object: MODELS.md's gap was that
# `Router` resolving `typed-decisions` was tested while nothing ever ran the checkpoint, so a
# fixture that records one without the other leaves half of it open.
TYPED_CASES = [
    ("invoice-variance", TYPED_INVOICE_VARIANCE, None, "invoice_processing",
     TYPED_INVOICE_QUESTIONS),
    ("invoice-clean", TYPED_INVOICE_CLEAN, None, "invoice_processing", TYPED_INVOICE_QUESTIONS),
    ("customer-service", "We were billed twice for March. Third time this year -- refund it "
                         "today or we are moving to a competitor.", None, "customer_service",
     TYPED_CUSTOMER_SERVICE_QUESTIONS),
    ("security-incident", {"alert": "impossible travel", "user": "ana@example.com",
                           "signins": [{"city": "Lagos", "at": "2026-03-18T09:02Z"},
                                       {"city": "Vilnius", "at": "2026-03-18T09:41Z"}],
                           "mfa": "satisfied by push, approved on the second prompt",
                           "prior_alerts_30d": 0}, None, "security_incidents",
     TYPED_SECURITY_QUESTIONS),
    ("agent-trace", {"run": "agt-7741", "tool_calls": 14, "wrote": ["s3://prod-reports/q1.csv"],
                     "errors": ["RateLimit on call 9, retried"],
                     "final": "uploaded the report, but the row count is 0"},
     None, "agent_trace_observability", TYPED_AGENT_TRACE_QUESTIONS),
    ("many-options", "The invoice totals 300,020 USD against a 214,300 USD order.", None, None,
     TYPED_MANY_OPTION_QUESTIONS),
    # Same ids as the two invoice cases, so the same workflow -- recording this as "no workflow"
    # because the state is different was the first thing the Java test caught.
    ("over-budget", TYPED_OVER_BUDGET_STATE, None, "invoice_processing",
     TYPED_INVOICE_QUESTIONS),
    ("off-workflow", "We were billed twice for March and want a refund today.", "en", None,
     TYPED_OFF_WORKFLOW_QUESTIONS),
    ("unbucketed-score", "Invoice INV-2026-8842 for 300,020 USD is three days overdue and the "
                         "vendor has put the next casting run on hold until it clears.", None,
     None, TYPED_UNBUCKETED_SCORE_QUESTIONS),
]


def _graph_revision(graph):
    """The `.laya-revision` stamp `prepare_checkpoint.py` wrote beside `graph`, or None.

    `graph` is recorded as a basename, which is the same string at every revision, so nothing in
    this file used to say WHICH revision traced the weights it was recorded from. The stamp is the
    only thing on disk that does. With it recorded, a `HF_REVISION` bump is caught by `--check`:
    the regenerated `revision` differs from the committed one and the parity cell goes red naming
    the bump, rather than a golden being re-recorded from new weights in silence.
    """
    # Imported rather than re-spelled: the stamp name and its layout belong to the script that
    # writes them, and a second copy here would be a constant that can drift from the only code
    # that produces the file it names.
    if HERE not in sys.path:
        sys.path.insert(0, HERE)
    from prepare_checkpoint import STAMP

    marker = (os.path.join(graph, STAMP) if os.path.isdir(graph) else graph + STAMP)
    try:
        with open(marker, "r", encoding="utf-8") as handle:
            recorded = handle.read().strip().split()
    except OSError:
        return None
    return recorded[0] if recorded else None


def typed_decisions_golden():
    """`ONNXAgent.predict` and `predict_batch` on the `typed-decisions` checkpoint.

    The sibling of `predict_golden`, against the third checkpoint. It is a separate family and a
    separate graph because a graph is traced from ONE checkpoint and `LAYA_ONNX_GRAPH` names one
    directory: pointing that at the typed graph while `predict.json` expects the multilingual one
    would re-record `predict.json` from the wrong weights, and both sides of that comparison come
    from the same mistake, so it passes. `LAYA_TYPED_ONNX_GRAPH` keeps the two unable to collide.

    Records `skipped` when the graph OR the checkpoint is absent, so `unverifiable` leaves the
    committed file alone rather than replacing it with a marker.

    Platform-sensitive in the last reported digit, as `predict_golden` is; the Java test's
    tolerance is the gate, not byte equality of this file.
    """
    import os

    graph = os.environ.get("LAYA_TYPED_ONNX_GRAPH")
    rig = os.environ.get("LAYA_FIXTURE_CHECKPOINTS", DEFAULT_CHECKPOINT_ROOT)
    model = "typed-decisions"
    if not graph or not os.path.exists(graph):
        return {"skipped": "set LAYA_TYPED_ONNX_GRAPH to a laya.onnx exported from the "
                           "typed-decisions checkpoint to record this family"}
    # The graph is not enough on its own: `ONNXAgent` reads the budgets, the fitted temperatures
    # and the tokenizer out of the checkpoint directory. Checked here because without it "graph
    # present, checkpoint absent" was the one mode of this family that raised a bare
    # `FileNotFoundError` from inside `laya/onnx_agent.py` instead of writing the marker every
    # sibling builder writes -- loud, but naming a path rather than the command to run.
    if not os.path.isfile(os.path.join(rig, model, "rl_agent_config.json")):
        return {"skipped": "no rl_agent_config.json for %s under %s: run "
                           "prepare_checkpoint.py --checkpoint %s" % (model, rig, model)}
    from laya.onnx_agent import ONNXAgent
    from laya.router import _TYPED_DECISION_WORKFLOWS

    agent = ONNXAgent(os.path.join(rig, model), onnx_path=graph)
    cfg = agent.cfg
    single = {}
    for cid, state, lang, workflow, questions in TYPED_CASES:
        if workflow is not None:
            questions = _typed_questions(workflow, questions)
        result = agent.predict(state, questions, lang=lang)
        single[cid] = {"state": state, "lang": lang, "workflow": workflow,
                       "questions": questions, "model": result["model"],
                       "answers": result["answers"], "usage": result["usage"]}

    # Batched over the real invoice schema, including the empty state and two short ones, so
    # collation and padding are exercised here too. The empty state is the one that matters: it
    # contributes 0 state tokens and still costs 296 input tokens of rendered questions, so a
    # port that skips an empty member rather than padding it gets a different batch shape.
    batch_states = [TYPED_INVOICE_VARIANCE, TYPED_INVOICE_CLEAN,
                    "INV-2026-1004, 980 USD, matches PO-3100 and delivery.",
                    "duplicate of INV-2026-1004", ""]
    batch_questions = _typed_questions("invoice_processing", TYPED_INVOICE_QUESTIONS)
    batches = []
    for batch_size, sort_by_length in ((None, False), (2, False), (3, True)):
        kwargs = {"sort_by_length": sort_by_length}
        if batch_size is not None:
            kwargs["batch_size"] = batch_size
        results = agent.predict_batch(batch_states, batch_questions, **kwargs)
        batches.append({"batch_size": batch_size, "sort_by_length": sort_by_length,
                        "states": batch_states, "questions": batch_questions,
                        "results": [{"model": r["model"], "answers": r["answers"],
                                     "usage": r["usage"]} for r in results]})

    return {
        "checkpoint": model,
        "graph": os.path.basename(graph),
        "revision": _graph_revision(graph),
        # What tells this checkpoint from the english one it was fine-tuned from, which ships the
        # identical tokenizer and the identical encoder. Asserted on the shared agent as it is
        # opened, so it gates every case below rather than being one more test among them: a
        # mismatch here means those numbers were produced by the wrong weights and comparing them
        # is worse than not running.
        "config": {
            "model_name": cfg["model_name"],
            "encoder": cfg["encoder"],
            "max_len": cfg["max_len"],
            "head_max_len": cfg["head_max_len"],
            # `agent.temperature*`, not `cfg[...]`: the agent clamps on load and the config
            # dict keeps the file's value, so the two disagree here and a port exposes only the
            # clamped one. Recording both is what makes the clamp visible -- a lone 0.5 cannot
            # be told from a temperature that was fitted at 0.5, and this checkpoint's
            # `choice:11+` is 0.1006 in the file and 0.5 in use.
            "temperature": list(agent.temperature),
            "temperature_by_options": dict(agent.temperature_by_options),
            "temperature_raw": list(agent.temperature_raw),
            "temperature_by_options_raw": dict(agent.temperature_by_options_raw),
        },
        "workflows": {name: sorted(ids) for name, ids in sorted(_TYPED_DECISION_WORKFLOWS.items())},
        "single": single,
        "batch": batches,
    }


def email_clean():
    """`laya.email`'s cleaner and state builder, over a corpus built from its own reasoning.

    Every case below is a rule the module's comments argue for, which is what makes this a
    contract rather than a sample: a marker that must fire, a near-miss that must NOT fire because
    it is ordinary prose, and the Unicode-sensitive sign-off rule whose tail is matched
    structurally. The near-misses matter more than the hits -- a cleaner that is too eager deletes
    the sender's actual request, which is worse than leaving boilerplate behind, and the module
    says so in four separate places.
    """
    from laya import email as email_mod

    q = "I cannot log in and need a password reset."
    cases = [
        # -- nothing to do
        ("empty", ""),
        ("plain", q),
        ("crlf", "line one\r\nline two\r\rline three"),
        ("literal-backslash-n", "first\\nsecond"),
        ("collapses-runs", "a    b\t\tc"),
        ("blank-paragraphs", "first\n\n\n\nsecond\n   \n\nthird"),

        # -- quote headers that MUST cut
        ("on-wrote", q + "\n\nOn Tue, 3 Sep 2025 at 10:04, Ana <ana@x.com> wrote:\n> older text"),
        ("em-escreveu", q + "\n\nEm ter., 3 de set. de 2025, Ana escreveu:\n> antigo"),
        ("el-escribio", q + "\n\nEl mar, 3 sept 2025 a las 10:04, Ana escribió:\n> viejo"),
        ("le-a-ecrit", q + "\n\nLe mar. 3 sept. 2025 a écrit :\n> ancien"),
        ("original-message", q + "\n\n-----Original Message-----\nolder"),
        ("mensagem-original", q + "\n\n-----Mensagem original-----\nantigo"),
        ("message-d-origine", q + "\n\n-----Message d'origine-----\nancien"),
        ("underscore-rule", q + "\n\n________________\nolder"),
        ("from-with-address", q + "\n\nFrom: Ana <ana@x.com>\nolder"),
        ("de-with-address", q + "\n\nDe: Ana <ana@x.com>\nantigo"),
        ("de-spaced-colon", q + "\n\nDe : Marie <marie@x.com>\nancien"),

        # -- near-misses that MUST NOT cut: the module names each of these as body text
        ("em-without-date", q + "\n\nEm resposta ao que você escreveu:\nmais detalhes"),
        ("le-without-date", q + "\n\nLe rapport que vous avez écrit :\nplus de détails"),
        ("from-as-prose", "From: my side the integration works, but please refund the charge."),
        ("de-as-date-range", "De: 10/09 a 15/09 estarei fora, por favor adie a cobranca."),
        ("quote-header-first-line", "On Tue, 3 Sep 2025, Ana <ana@x.com> wrote:\nstill the body"),
        # a header with no text above it: the message is what follows
        ("forward-gmail", "---------- Forwarded message ---------\nFrom: Ana <ana@x.com>\nDate: Mon, Dec 21, 2026 at 9:14 AM\nSubject: Refund\n\nPlease refund me.\n\nOn Tue, 22 Dec 2026, Bob <bob@x.com> wrote:\nolder"),
        ("forward-after-blank-lines", "\n\n---------- Forwarded message ---------\nFrom: Ana <ana@x.com>\nDate: Mon, Dec 21, 2026 at 9:14 AM\nSubject: Refund\n\nPlease refund me."),
        ("forward-apple-below-text", q + "\n\nBegin forwarded message:\n\nFrom: Ana <ana@x.com>\nDate: Mon, Dec 21, 2026 at 9:14 AM\nSubject: Refund\n\nolder"),
        ("forward-thunderbird", "\n-------- Forwarded Message --------\nSubject: Refund\nDate: Mon, 21 Dec 2026\nFrom: Ana <ana@x.com>\n\nPlease refund me."),
        ("reply-under-wrapped-attribution", "On Mon, Dec 21, 2026 at 9:14 AM Help\n<help@x.com> wrote:\n> Hi\n\nPlease refund me."),
        ("dated-sentence-above-attribution", q + "\nOn 3 March I was charged\nOn Tue, 22 Dec 2026, Bob <bob@x.com> wrote:\nolder"),
        ("dated-sentence-above-undated-attribution", "On 3 March I was charged\nOn Monday Bob <bob@x.com> wrote:\nolder"),
        ("forward-body-like-a-field", "---------- Forwarded message ---------\nFrom: Ana <ana@x.com>\nSubject: Hi\n\nRefund: order 12\n\nOn Tue, 22 Dec 2026, Bob <bob@x.com> wrote:\nolder"),

        # -- the bare-name Outlook header needs its neighbour to be told from prose
        ("from-name-then-sent", q + "\n\nFrom: Maria Souza\nSent: Tuesday\nolder"),
        ("de-name-then-enviado", q + "\n\nDe: Maria Souza\nEnviado: terca\nantigo"),
        ("de-name-then-envoye", q + "\n\nDe : Marie Dupont\nEnvoyé : mardi\nancien"),
        ("from-name-then-date-year", q + "\n\nFrom: Maria Souza\nDate: 3 Sep 2025\nolder"),
        ("de-name-no-neighbour", q + "\n\nDe: Maria Souza\nPara: 15/09\nstill body"),

        # -- Gmail's wrapped attribution: the tail cuts and takes its head with it
        ("wrapped-attribution", q + "\n\nEm ter., 3 de set. de 2025,\nfulano@x.com> escreveu:\n> antigo"),
        ("wrapped-attribution-fr", q + "\n\nLe mar. 3 sept. 2025,\nsupport@x.com> a écrit :\n> ancien"),
        ("attribution-tail-no-head", q + "\n\nfulano@x.com> escreveu:\n> antigo"),

        # -- quoted lines are dropped wherever they appear
        ("angle-quoted", q + "\n> quoted\n  > indented quote\nmore of my message"),

        # -- sign-offs. The search window starts at 60% of the lines, so each needs a body.
        ("signoff-regards-name", "\n".join([q] * 9 + ["Regards, Ana", "x@y.com"])),
        ("signoff-latin-ext-name", "\n".join([q] * 9 + ["Regards, Łukasz", "x@y.com"])),
        # The case INITIAL governs: Lo is a letter a name may begin with, and `str.isupper()`
        # is false for every caseless script, so UPPER here would lose the sign-off.
        ("signoff-caseless-name", "\n".join([q] * 9 + ["Regards, 山田", "x@y.com"])),
        # And the near-miss next to it: a Portuguese closing allows no trailing words at all,
        # so the same name after `Obrigado` is a sentence, not a signature.
        ("not-signoff-pt-with-name", "\n".join([q] * 9 + ["Obrigado, 山田", "x@y.com"])),
        ("signoff-titlecase-name", "\n".join([q] * 9 + ["Regards, ǅarko", "x@y.com"])),
        ("signoff-combining-name", "\n".join([q] * 9 + ["Regards, José", "x@y.com"])),
        ("signoff-dashes", "\n".join([q] * 9 + ["--", "Ana"])),
        ("signoff-warmest", "\n".join([q] * 9 + ["Warmest regards, Ana"])),
        ("signoff-and-regards", "\n".join([q] * 9 + ["Thanks and regards, Ana"])),
        ("signoff-many-thanks", "\n".join([q] * 9 + ["Many thanks, Ana"])),
        # NOT sign-offs: the next word is not a name
        ("not-signoff-sentence", "\n".join([q] * 9 + ["Thanks for the quick reply."])),
        ("not-signoff-lowercase-other-script", "\n".join([q] * 9 + ["Thanks, żaneta"])),
        ("not-signoff-symbol-name", "\n".join([q] * 9 + ["Thanks, Ⓐ"])),
        ("not-signoff-zwnj", "\n".join([q] * 9 + ["Thanks, क्‌ष"])),
        # pt/es/fr closings cut only when they stand alone
        ("signoff-atenciosamente", "\n".join([q] * 9 + ["Atenciosamente,", "Ana"])),
        ("signoff-cordialement", "\n".join([q] * 9 + ["Cordialement,", "Marie"])),
        ("signoff-saudacoes", "\n".join([q] * 9 + ["Saudações!"])),
        ("not-signoff-obrigado-mas", "\n".join([q] * 9 + ["Obrigado pelo retorno, mas preciso do estorno."])),
        ("not-signoff-merci-mais", "\n".join([q] * 9 + ["Merci pour votre aide, mais le probleme persiste."])),
        # a closing before the window is left alone
        ("signoff-too-early", "Regards, Ana\n" + "\n".join([q] * 12)),

        # -- device footers: only a line that is nothing but the footer
        ("footer-iphone", "\n".join([q] * 9 + ["Sent from my iPhone"])),
        ("footer-samsung", "\n".join([q] * 9 + ["Enviado do meu smartphone Samsung Galaxy."])),
        ("footer-envoye-iphone", "\n".join([q] * 9 + ["Envoyé depuis mon iPhone"])),
        ("footer-get-outlook", "\n".join([q] * 9 + ["Get Outlook for iOS"])),
        ("not-footer-with-request", "\n".join([q] * 9 + ["Enviado do meu celular o comprovante ontem."])),

        # -- disclaimers: a paragraph goes whole only when every sentence is boilerplate
        ("disclaimer-en", q + "\n\nThis email and its contents are confidential and intended solely "
                              "for the addressee."),
        ("disclaimer-en-wrapped", q + "\n\nThis email and its contents are\nconfidential and intended "
                                      "solely for the addressee."),
        ("disclaimer-received-in-error", q + "\n\nIf you have received this email in error please "
                                             "delete it."),
        ("disclaimer-pt", q + "\n\nEsta mensagem e seus anexos sao confidenciais e de uso exclusivo "
                              "do destinatario."),
        ("disclaimer-es", q + "\n\nEste mensaje es confidencial y para uso exclusivo del destinatario."),
        ("disclaimer-fr", q + "\n\nCe message est confidentiel et destiné uniquement au destinataire."),
        ("disclaimer-fr-usage-exclusif", q + "\n\nUsage exclusif du destinataire."),
        ("disclaimer-fr-usage-exclusif-fused",
         "The account is locked\nUsage exclusif du destinataire."),
        ("disclaimer-print", q + "\n\nAntes de imprimir pense no meio ambiente."),
        ("disclaimer-mixed-paragraph", "Please refund the charge. This email and its contents are "
                                       "confidential and intended solely for the addressee."),
        ("disclaimer-fused-line", "The account is locked\nThis email and its contents are confidential "
                                  "and intended solely for the addressee."),
        # NOT disclaimers: the bare word is a sender's own
        ("not-disclaimer-question", "Is this confidential?"),
        ("not-disclaimer-colon", "Confidential: I need a refund."),
        ("not-disclaimer-print", "Antes de imprimir o boleto, confira o valor."),
        ("not-disclaimer-contract", "Preciso do contrato confidencial assinado."),
        ("not-disclaimer-fr-contract", "Je voudrais le contrat confidentiel signé."),

        # -- cases that exist because a mutant survived without them. Each one is the smallest
        # input that tells the port's rule apart from the plausible wrong rule next to it.
        #
        # A mark whose canonical combining CLASS is zero. U+034F is category Mn, so it is dropped
        # before the tail is matched and the name reads as one token; the combining-class table
        # would keep it, and a kept non-word character ends the scan short of the line.
        ("signoff-class-zero-mark", "\n".join([q] * 9 + ["Regards, Jo\u034Fse"])),
        # A mark with NO base: it follows a space, so the reference keeps it, and a kept mark is
        # not a token opener -- `[^\W\d_]` excludes marks -- so this is NOT a sign-off.
        ("not-signoff-baseless-mark", "\n".join([q] * 9 + ["Regards, \u0301Ana"])),
        # 44 characters: a sign-off by every other rule, kept only by the 40-character limit.
        ("not-signoff-too-wide",
         "\n".join([q] * 9 + ["Regards, Anastasia Konstantinopolitanopoulos"])),
        # A fourth token: `{0,3}` is the whole rule, so four names are a sentence.
        ("not-signoff-four-tokens", "\n".join([q] * 9 + ["Regards, Ana Maria Souza Lima"])),
        # The wrapped-attribution tail pops the line above it ONLY when that line is the
        # `On/Em/El/Le ...` head it belongs to. Here it is ordinary prose and must survive.
        ("attribution-tail-keeps-prose", q + "\nSee the details below.\nfulano@x.com> escreveu:\n> antigo"),
        # U+0085 is a line terminator to Java and an ordinary character to Python's `.`, so a
        # header spanning one is recognised by the reference and only by a port that says so.
        ("quote-header-across-u0085", q + "\n\nOn Tue, 3 Sep 2025\u0085Ana wrote:\n> older"),
        # U+00A0 is Python `\s` and is not Java's; U+001C is Python `\s` and is not even
        # White_Space, so it is missed by Java's Unicode `\s` as well as by its default one.
        ("quote-header-nbsp-indent", q + "\n\n\u00A0On Tue, 3 Sep 2025, Ana wrote:\n> older"),
        ("quote-header-u001c-indent", q + "\n\n\u001COn Tue, 3 Sep 2025, Ana wrote:\n> older"),
        # Python's `\d` is the Nd category, not ASCII. The date these headers require can be
        # written in any decimal script, and an ASCII-only port keeps the quoted history instead.
        ("quote-header-arabic-indic-date",
         q + "\n\nEm ter., \u0663 de set. de \u0662\u0660\u0662\u0665, Ana escreveu:\n> antigo"),
        ("header-next-devanagari-year",
         q + "\n\nFrom: Maria Souza\nDate: 3 Sep \u0968\u0966\u0968\u096B\nolder"),

        # -- the signature window, `max(1, min(int(len * 0.6), len - 8))`. Every part of that
        # formula was unpinned: a review mutated the ratio to 0.55 and to 0.9, the offset to 9
        # and to 2, and the floor to 2, and all five left the suite green. These five cases are
        # the smallest inputs under 60 lines on which each mutant's window reaches a different
        # line from the real one -- found by searching, not derived, because deriving them by
        # hand gets the `min` the wrong way round.
        ("window-floor-of-one", "\n".join(["Regards, Ana" if i == 1 else q for i in range(2)])),
        ("window-offset-dominates", "\n".join(["Regards, Ana" if i == 1 else q for i in range(4)])),
        ("window-offset-excludes", "\n".join(["Regards, Ana" if i == 1 else q for i in range(10)])),
        ("window-ratio-excludes", "\n".join(["Regards, Ana" if i == 9 else q for i in range(18)])),
        ("window-ratio-includes", "\n".join(["Regards, Ana" if i == 12 else q for i in range(21)])),

        # -- the device-footer width gate, 60 code points against the sign-off's 40. Both
        # directions, because a review found `<= 60` mutable to 41 and to 200 with nothing
        # failing.
        ("footer-at-the-width-limit",
         "\n".join([q] * 9 + ["Sent from my iphone using " + "a" * 34])),
        ("footer-just-over-the-limit",
         "\n".join([q] * 9 + ["Sent from my iphone using " + "a" * 35])),

        # -- the body-side strip is Python's `str.strip()`, which takes U+00A0 and U+2007 where
        # `String.trim()` does not. The subject side was pinned and the body side was not, and
        # swapping it for `trim()` left the suite green while returning a leading space.
        ("body-strip-is-pythons", "\u00a0Refund please\u2007"),
        ("body-strip-both-ends", "\u2007\u00a0Please refund\u00a0"),

        # -- outside the BMP. The first sweep of this port had no astral character in it and
        # passed on 40,000 cases; a corpus of them found four defects at once. Each case below
        # is one of them, because the units the reference counts are CODE POINTS and the units
        # Java reaches for are chars.
        #
        # A word boundary. U+12432 is a letter-number, which is a word character to Python, so
        # there is no boundary after "mensagem" and this paragraph is NOT a disclaimer. An ASCII
        # `\\b` finds a boundary anyway and deletes the sentence whole.
        ("astral-word-char-breaks-no-boundary",
         "Esta mensagem\U00012432 e confidencial."),
        # And the same shape where the reference DOES match, so the fix cannot be "never match".
        ("astral-elsewhere-still-matches",
         "Esta mensagem e confidencial e de uso exclusivo do destinatario\U00012432."),
        # A 40-code-point closing is 41 Java chars with one astral letter in it, so a char count
        # leaves the signature in.
        ("astral-signoff-at-the-width-limit",
         "\n".join([q] * 9 + ["Regards, \U0001D400" + "A" * 30])),
        ("astral-signoff-just-over-the-limit",
         "\n".join([q] * 9 + ["Regards, \U0001D400" + "A" * 31])),
        # A combining mark outside the BMP: Java's word class holds it and Python's does not, so
        # the view substitutes it -- one code point for one code point, which is what keeps the
        # `[^.]{0,80}` window counting the same.
        ("astral-mark-in-a-disclaimer",
         "Esta mensagem e confidencial\U00011001 e de uso exclusivo do destinatario."),

        # -- everything at once
        ("full-stack", "\n".join(
            [q, "Please check the attached receipt.", ""]
            + [q] * 7
            + ["Atenciosamente,", "Ana Souza", "Enviado do meu iPhone", "",
               "Esta mensagem e confidencial e de uso exclusivo do destinatario.", "",
               "Em ter., 3 de set. de 2025, Bruno <bruno@x.com> escreveu:",
               "> mensagem antiga"])),
    ]
    budgets = [
        ("budget-default", "x" * 50 + " " + q, 3000),
        ("budget-tiny", q, 12),
        ("budget-cut-mid-word", "abcdefghij " * 10, 25),
        # the 4x pre-truncation bound: input longer than max_chars*4 is cut before matching
        ("budget-four-x-bound", ("word " * 400) + "This email is confidential and intended solely "
                                                  "for the addressee.", 100),
        ("budget-zero", q, 0),
        # A NEGATIVE budget is not a zero budget. Python slices twice, at `max_chars * 4` and at
        # `max_chars`, and a negative index drops the LAST |n| code points rather than everything
        # -- so the reference answers with a tail-trimmed body where this port used to answer
        # with nothing. Every one of the 17 differing body-and-budget combinations a review found
        # was negative, and the Java test asserted the empty string as correct.
        ("budget-negative-small", q, -5),
        ("budget-negative-one", q, -1),
        ("budget-negative-astral", "\U0001D400" * 20, -2),
        ("budget-negative-empties", "x" * 60, -12),
        # A budget that lands between a high and a low surrogate. Python slices by code point and
        # returns the whole character; a char-index cut returns half of one, which is not a
        # character the reference can produce.
        ("budget-splits-a-surrogate-pair", "ab\U0001D400cd\U0001D400ef", 3),
        ("budget-ends-on-a-surrogate-pair", "ab\U0001D400cd", 4),
        ("budget-all-astral", "\U0001D400\U0001D401\U0001D402\U0001D403", 2),
        # And the pre-truncation bound, which is max_chars * 4 code points.
        # The pre-truncation bound is max_chars * 4 CODE POINTS, and it decides whether the
        # disclaimer below is inside the window at all. Cut by char index the window is half as
        # wide, the disclaimer arrives truncated, the truncated fragment no longer matches, and
        # it survives into the model's input instead of being stripped. The final cut hides this
        # for most inputs, which is why the case is this specific: 3 astral characters and a
        # budget of 11.
        ("budget-four-x-bound-astral",
         "\U0001D400\U0001D400\U0001D400 This email is confidential and intended solely for "
         "the addressee.", 11),
    ]
    states = [
        ("state-plain", "Refund request", q, None, True, 3000, {}),
        ("state-with-sender", "Refund request", q, "ana@x.com", True, 3000, {}),
        ("state-unclean", "Refund request", q + "\n\nSent from my iPhone", None, False, 3000, {}),
        ("state-extra-fields", "Refund", q, "ana@x.com", True, 3000,
         {"priority": "high", "ticket": 42, "dropped": None}),
        ("state-blank-subject", "   ", q, None, True, 3000, {}),
        ("state-none-ish", "", "", None, True, 3000, {}),
        ("state-budget", "S", "y" * 80, None, True, 20, {}),
    ]
    return {
        "cleaned": [{"name": name, "body": body,
                     "result": email_mod.clean_email_body(body)}
                    for name, body in cases],
        "budgets": [{"name": name, "body": body, "max_chars": n,
                     "result": email_mod.clean_email_body(body, max_chars=n)}
                    for name, body, n in budgets],
        "states": [{"name": name, "subject": subject, "body": body, "sender": sender,
                    "clean": clean, "max_chars": n, "extra": extra,
                    "result": email_mod.email_state(subject, body, sender=sender, clean=clean,
                                                    max_chars=n, **extra)}
                   for name, subject, body, sender, clean, n, extra in states],
        # The re-export the module exists to keep working for callers who import it from here.
        "questions_match_presets": (
            email_mod.email_questions() == __import__("laya.presets", fromlist=["x"])
            .email_questions()),
    }


def decode_text():
    """What `Tokenizer.decode` must return, per checkpoint, recorded from the reference.

    Decoding has no Python reference to port -- it lives in the Rust `tokenizers` crate -- so this
    family is the only specification the Java side has, and the three rules it pins were each
    wrong on the first attempt:

      * a character outside the ByteLevel stand-in alphabet is KEPT as its own UTF-8 bytes, not
        dropped. The english vocabulary mixes byte-level tokens like "\\u0120world" with 23 added
        tokens whose content is literal whitespace -- id 50275 is three real spaces -- and dropping
        unmapped characters got 414 of 5,312 texts wrong.
      * the ByteLevel fallback is per TOKEN, not per character: one unmapped character and the
        whole token uses its raw bytes.
      * ByteFallback does NOT decode lossily. It tries strict UTF-8 and, on failure, emits one
        U+FFFD per BYTE of the run. Lossy decoding emits one per maximal subpart, which differs
        the moment a window boundary cuts a multi-byte character -- 629 of 201,279 window slices.

    The SLICES are the point of this family. `predictLong` cuts a tokenized state into windows at
    arbitrary offsets and decodes each one, so a boundary lands inside a multi-byte character
    routinely. Every whole-text decode agreed while 629 slices did not, so a fixture of whole
    texts would have shipped the bug.
    """
    import os

    rig = os.environ.get("LAYA_FIXTURE_CHECKPOINTS", DEFAULT_CHECKPOINT_ROOT)

    # Chosen for where a decoder breaks, not for coverage of prose.
    texts = [
        "Hello world",
        "",
        " ",
        "   ",                                  # an added token whose content is literal spaces
        "\t",
        "a\tb\nc",                              # multilingual inserts a space after the newline
        "café résumé",
        "注文をキャンセル",     # 3-byte characters, split often
        "مرحبا",
        "क्‌ष",             # ZWNJ, which is Cf and not a mark
        "\U0001f600",                           # 4-byte, the shortest ByteFallback run
        "emoji \U0001f600 here",
        "\U0001f1ec\U0001f1e7",                 # a flag: two regional indicators
        "▁literal marker",                 # the Metaspace marker as ORDINARY TEXT
        "pre▁fix",
        " nbsp figure",
        "<0x41>",                               # a byte token spelled out in ordinary text
        "a<0xFF>b",
        "",
        "",                               # private use
        "\U000f0000",                           # unassigned: four ByteFallback tokens
        "I cannot log in and need a password reset.",
        "Esta mensagem e confidencial.",
    ]

    out = {"texts": texts, "by": {}}
    for name in ("english", "multilingual"):
        root = os.path.join(rig, name)
        tokenizer_json = os.path.join(root, "tokenizer", "tokenizer.json")
        if not os.path.isfile(tokenizer_json):
            out["by"][name] = {"skipped": "checkpoint not present at %s" % root}
            continue
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(tokenizer_json)
        cases = []
        for text in texts:
            ids = tok.encode(text, add_special_tokens=False).ids
            # Every cut point at several widths: this is the predictLong shape, and the only
            # place the ByteFallback rule is observable.
            slices = []
            for size in (1, 2, 3, 5):
                for start in range(0, max(1, len(ids)), max(1, size)):
                    chunk = ids[start:start + size]
                    if chunk:
                        slices.append({"start": start, "size": size,
                                       "decoded": tok.decode(chunk)})
            with_specials = tok.encode(text, add_special_tokens=True).ids
            cases.append({
                "text": text,
                "ids": list(ids),
                "decoded": tok.decode(ids),
                "slices": slices,
                "with_specials": {
                    "ids": list(with_specials),
                    # NOT "skipped": a lone `skipped` key is this script's marker for a family it
                    # could not regenerate, and naming a data field that way once made this very
                    # family look unregenerable.
                    "skipping_specials": tok.decode(with_specials),
                    "kept": tok.decode(with_specials, skip_special_tokens=False),
                },
            })
        out["by"][name] = {
            # What this tokenizer IS, so a fixture recorded against a different checkpoint cannot
            # be mistaken for a matching one -- the same guard tokenizer_ids applies.
            "decoder": _decoder_shape(tokenizer_json),
            "cases": cases,
        }
    out["mixed_token"] = _mixed_token_scope()
    out["synthetic_decoders"] = _synthetic_decoders()
    return out


def _synthetic_decoders():
    """What the crate does with the decoder shapes no shipped checkpoint declares.

    `TokenDecoder` implements six decoders because a checkpoint may declare any of them, but the
    two shipped ones between them use four: english is `ByteLevel`, multilingual is
    `Sequence[Replace, ByteFallback, Fuse]`. So `Strip` shipped with no coverage at all -- a 44
    line decoder with a documented start/stop semantic that an adversarial mutant could gut while
    all 191 recorded cases passed -- and the `hex` helper's refusal of lowercase byte tokens had
    nothing exercising it either.

    Rather than assert what the implementation was written to do, each shape below is a real
    tokenizer the crate is asked to decode, exactly as `mixed_token` is. `byte_fallback` is set on
    the model so the port's loader guard, which refuses a vocabulary that could drop a character
    without trace, is satisfied by something other than a full byte-level alphabet.
    """
    import io
    import os
    import tempfile

    try:
        from tokenizers import Tokenizer
    except ImportError:
        return {"skipped": "the tokenizers package is not installed"}

    def spec_for(decoder, vocab):
        spec = {
            "version": "1.0", "truncation": None, "padding": None,
            "added_tokens": [], "normalizer": None, "pre_tokenizer": None,
            "post_processor": None,
            "model": {"type": "BPE", "dropout": None, "unk_token": None,
                      "continuing_subword_prefix": None, "end_of_word_suffix": None,
                      "fuse_unk": False, "byte_fallback": True, "ignore_merges": True,
                      "vocab": vocab, "merges": []},
        }
        # `decoder=None` means the key is ABSENT, which is its own code path -- not a decoder
        # whose type is null.
        if decoder is not None:
            spec["decoder"] = decoder
        return spec

    shapes = {
        # Strip removes up to `start` leading and up to `stop` trailing copies of `content`, per
        # TOKEN. The crate serialises the Python `Strip(content, left, right)` as start/stop,
        # which is why those are the field names the port reads.
        "strip": {
            "why": "Strip, which no shipped checkpoint declares",
            "spec": spec_for(
                {"type": "Strip", "content": " ", "start": 2, "stop": 1},
                {"  hello ": 0, " x": 1, "  ": 2, "no": 3}),
            "ids": [[0], [1], [3], [0, 3]],
            # The crate PANICS on these, so there is no reference answer to record: stripping 2
            # leading spaces from the two-space token leaves an empty slice and `stop` then
            # indexes backwards through it -- "slice index starts at 2 but ends at 1", a Rust
            # panic that crosses the FFI boundary as pyo3_runtime.PanicException. The port guards
            # the same arithmetic (`to > from`) and returns "". That difference is deliberate and
            # is asserted on the Java side: a decoder that aborts the process on a token that is
            # all `content` is not behaviour worth reproducing.
            "crate_panics": [[2], [2, 2]],
        },
        # Which `<0x..>` spellings the crate reads as a BYTE. Its predicate is a length-6 token
        # starting "<0x" and ending ">", parsed by Rust's `u8::from_str_radix(.., 16)` -- which is
        # case-INSENSITIVE and accepts a leading "+". This port had it backwards, rejecting
        # lowercase and "+" with a comment asserting the crate wrote these uppercase only.
        #
        # The "+" case needs its own token: with only the upper/lower pair here, a mutant that
        # re-broke "+" passed all 195 cases. "<0x 5>" and "<0XFF>" record the other side of the
        # boundary -- a space is not a digit, and the "<0x" prefix IS case-sensitive -- so the
        # rule is pinned from both directions rather than only where it says yes.
        "bytefallback_hex_case": {
            "why": "which byte-token spellings the crate reads as a byte",
            "spec": spec_for(
                {"type": "ByteFallback"},
                {"<0xFF>": 0, "<0xff>": 1, "<0x41>": 2, "<0x61>": 3, "a": 4,
                 "<0x+5>": 5, "<0x 5>": 6, "<0XFF>": 7, "<0xfF>": 8,
                 "<0xF3>": 9, "<0xB0>": 10, "<0x80>": 11}),
            # The last four are a TRUNCATED multi-byte run, which is the only shape that can tell
            # lossy decoding from one replacement per byte: F3 B0 is a single maximal subpart
            # (lossy gives ONE U+FFFD) and two unusable bytes (the crate gives TWO). Every other
            # invalid run in this vocabulary is a single byte, where both rules agree -- so a
            # mutant that made this decoder lossy passed all 195 cases.
            "ids": [[2], [3], [1], [0], [2, 3], [0, 0], [1, 4],
                    [5], [6], [7], [8], [5, 4], [6, 4], [7, 4],
                    [9, 10], [9, 10, 11], [9, 10, 11, 11], [4, 9, 10, 4]],
        },
        # No `decoder` key at all. The crate's fallback is `tokens.join(" ")` -- a SPACE -- and
        # this port joined with nothing, which was wrong for every multi-token decode. Neither
        # shipped checkpoint can reach it, because both declare a decoder.
        "no_decoder": {
            "why": "no decoder section: the separator the crate falls back to",
            "spec": spec_for(None, {"ab": 0, "cd": 1, "ef": 2, " ": 3}),
            "ids": [[0], [0, 1], [0, 1, 2], [0, 3, 1], [3, 3]],
        },
        # A Sequence inside a Sequence. The crate chains `decode_chain` and returns a LIST, so the
        # outer sequence's next step sees the inner one's pieces; re-joining them collapsed the
        # boundaries. Strip is the step that can tell, because it acts per piece.
        "nested_sequence": {
            "why": "a Sequence nested in a Sequence keeps its pieces",
            "spec": spec_for(
                {"type": "Sequence", "decoders": [
                    {"type": "Sequence", "decoders": [
                        {"type": "Replace", "pattern": {"String": "\u2581"}, "content": " "},
                        {"type": "ByteFallback"}]},
                    {"type": "Strip", "content": " ", "start": 1, "stop": 0}]},
                {"\u2581Hello": 0, "\u2581world": 1, "\u2581": 2, "\u2581a": 3}),
            "ids": [[0, 1], [2, 2, 0], [2, 3, 2], [0], [3]],
        },
        # Whether a failed ByteFallback run is one piece of N replacement characters or N pieces
        # of one. Only a per-piece step after it can tell, so Replace looks for the PAIR: it
        # matches if the two characters ended up in the same piece.
        "bytefallback_piece_boundaries": {
            "why": "a failed byte run is one piece per byte, not one piece of N",
            "spec": spec_for(
                {"type": "Sequence", "decoders": [
                    {"type": "ByteFallback"},
                    {"type": "Replace", "pattern": {"String": "\ufffd\ufffd"},
                     "content": "X"}]},
                {"<0xF3>": 0, "<0xB0>": 1, "<0x80>": 2, "hi": 3}),
            "ids": [[0, 1], [0, 1, 2], [3, 0, 1, 3], [0, 1, 2, 2], [3]],
        },
    }

    for name, shape in shapes.items():
        path = os.path.join(tempfile.mkdtemp(), "tokenizer.json")
        io.open(path, "w", encoding="utf-8").write(json.dumps(shape["spec"]))
        tok = Tokenizer.from_file(path)
        shape["cases"] = [{"ids": ids, "decoded": tok.decode(ids, skip_special_tokens=False)}
                          for ids in shape.pop("ids")]
        # A shape whose cases all decoded to the same thing would pin nothing, and these are
        # hand-chosen rather than swept, so the check is worth its one line.
        distinct = {case["decoded"] for case in shape["cases"]}
        if len(distinct) < 2:
            raise AssertionError(
                "the %s shape's cases all decode to %r, so they cannot tell any rule apart"
                % (name, distinct.pop()))
    return shapes


def _mixed_token_scope():
    """Whether the ByteLevel fallback is scoped to a TOKEN or to a CHARACTER, from the crate.

    Neither real checkpoint can answer this. Their byte-level tokens are entirely stand-in
    alphabet and their added tokens are entirely literal whitespace, so both rules produce the
    same bytes for every token in both vocabularies -- a mutant that swaps per-token for
    per-character passed all 190 recorded cases. The rules differ only for a token that MIXES
    the two, so this builds a vocabulary that has one and records what the crate does with it.

    The separating token is "Ġ ": U+0120 is the stand-in for byte 0x20, and the literal
    space after it is not in the alphabet at all.

      per TOKEN     -> every character contributes its own UTF-8 bytes: C4 A0 20 -> "Ġ "
      per CHARACTER -> the mapped one contributes its byte:             20 20     -> "  "

    The spec travels in the fixture rather than being written twice, so the Java test loads the
    same bytes the crate was asked about.
    """
    import io
    import os
    import tempfile

    try:
        from tokenizers import Tokenizer
    except ImportError:
        return {"skipped": "the tokenizers package is not installed"}

    mixed = "Ġ "

    # Every single-byte alphabet symbol, from the crate's own table rather than a transcription.
    # The port's loader refuses a vocabulary that cannot represent some text, and a vocabulary of
    # three tokens cannot -- so the three interesting tokens join a complete byte-level one. They
    # do not interact: decoding is driven by the ids this records, not by what else is present.
    from tokenizers.pre_tokenizers import ByteLevel as ByteLevelPre

    vocab = {}
    for symbol in sorted(ByteLevelPre.alphabet()):
        vocab[symbol] = len(vocab)
    interesting = {}
    for token in (mixed, "Ġhi", "   "):
        if token not in vocab:
            vocab[token] = len(vocab)
        interesting[token] = vocab[token]

    spec = {
        "version": "1.0", "truncation": None, "padding": None,
        "added_tokens": [], "normalizer": None,
        # The pre-tokenizer matches the decoder. It plays no part in decoding, but the port's
        # loader refuses a vocabulary where a character could be dropped without trace -- no
        # unk_token, no byte_fallback, no byte-level pre-tokenizer -- and that guard is right.
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": True, "trim_offsets": True,
                          "use_regex": True},
        "post_processor": None,
        "decoder": {"type": "ByteLevel", "add_prefix_space": True, "trim_offsets": True,
                    "use_regex": True},
        "model": {"type": "BPE", "dropout": None, "unk_token": None,
                  "continuing_subword_prefix": None, "end_of_word_suffix": None,
                  "fuse_unk": False, "byte_fallback": False, "ignore_merges": True,
                  "vocab": vocab, "merges": []},
    }

    path = os.path.join(tempfile.mkdtemp(), "tokenizer.json")
    io.open(path, "w", encoding="utf-8").write(json.dumps(spec))
    tok = Tokenizer.from_file(path)

    cases = [
        {"why": "the mixed token alone: the whole point",
         "ids": [interesting[mixed]]},
        {"why": "entirely in the alphabet", "ids": [interesting["Ġhi"]]},
        {"why": "entirely literal", "ids": [interesting["   "]]},
        {"why": "a mixed token beside a plain one",
         "ids": [interesting[mixed], interesting["Ġhi"]]},
    ]
    for case in cases:
        case["decoded"] = tok.decode(case["ids"], skip_special_tokens=False)

    scope = "token" if cases[0]["decoded"] == mixed else (
        "character" if cases[0]["decoded"] == "  " else "neither")
    if scope != "token":
        raise AssertionError(
            "the crate's ByteLevel fallback is scoped per %s, and the port assumes per token; "
            "decoding the mixed token gave %r" % (scope, cases[0]["decoded"]))
    return {"spec": spec, "separating_token": mixed, "scope": scope, "cases": cases}



def _window_question(options, words=4, instructions="Pick one."):
    """An internal question dict with a controllable head size.

    `state_room` is `max_len - len(head) - 1`, and the head is the instructions plus one
    `[MASK]`-prefixed span per option -- so the option count is the knob that drives the room down
    and makes every clamping branch of `window_budget` reachable.
    """
    crit = {}
    for i in range(options):
        crit["opt%03d" % i] = " ".join("criterion%d word%d" % (i, w) for w in range(words))
    return {"t": "choice", "ins": instructions, "crit": crit}


#: (case id, which rooms the questions should leave, kwargs for window_budget).
#:
#: The rooms are named, not counted. `state_room` depends on the tokenizer, so the option count
#: that clamps the default window on one checkpoint does nothing on the other -- english falls to
#: a hard clamp at 100 four-word options and has no room at all by 150, while multilingual still
#: has 414 of room at 150 and only hard-clamps at 200. A list of literal counts covered every
#: branch on english and reached ZERO of the three warning branches on multilingual, which the
#: coverage check at the end of `window_plan` caught. So each case asks for "roomy", "mild" or
#: "hard" and the count is resolved per checkpoint by measurement.
#:
#: The warning TEXT is recorded verbatim rather than counted: it is the only thing that tells a
#: caller why their scan needs 3x the forward passes, and a port that clamped correctly while
#: saying nothing would pass a test that only checked the numbers.
WINDOW_BUDGET_CASES = [
    # No questions at all: nothing to fit, so the caller's window (or the default) stands and the
    # room is reported as that size rather than measured.
    ("no-questions", [], {}),
    ("no-questions-explicit-window", [], {"window": 128}),
    ("no-questions-explicit-stride", [], {"window": 128, "stride": 32}),
    # Plenty of room, so nothing is clamped and the defaults apply.
    ("roomy-default", ["roomy"], {}),
    ("roomy-explicit-window", ["roomy"], {"window": 100}),
    ("roomy-explicit-stride", ["roomy"], {"window": 100, "stride": 25}),
    # stride == window: reads every token, no overlap. Allowed.
    ("stride-equals-window", ["roomy"], {"window": 100, "stride": 100}),
    ("stride-one", ["roomy"], {"window": 100, "stride": 1}),
    # An explicit window wider than the room is clamped, with its own warning.
    ("explicit-window-over-room", ["hard"], {"window": 100000}),
    ("explicit-window-over-room-mild", ["mild"], {"window": 100000}),
    # The DEFAULT window clamped mildly (under 2x) stays silent...
    ("default-clamped-mild", ["mild"], {}),
    # ...and clamped hard (at or past 2x) warns, naming the remedy.
    ("default-clamped-hard", ["hard"], {}),
    # The caller's stride was a 50% step for the window they ASKED for, and the library reduced
    # the window underneath them: that is the library's clamp, so the stride is reduced too.
    ("stride-valid-for-requested-window", ["hard"], {"window": 100000, "stride": 50000}),
    # A stride that overshoots the window the caller asked for is the caller's own mistake.
    ("stride-past-requested-window", ["roomy"], {"window": 100, "stride": 150}),
    ("stride-past-default-window", ["roomy"], {"stride": 100000}),
    # Zero and negative are "unset", not errors: `window if (window and window > 0)`.
    ("window-zero-is-unset", ["roomy"], {"window": 0}),
    ("window-negative-is-unset", ["roomy"], {"window": -5}),
    ("stride-zero-is-unset", ["roomy"], {"window": 100, "stride": 0}),
    ("stride-negative-is-unset", ["roomy"], {"window": 100, "stride": -3}),
    # Several questions: the SMALLEST room decides, because the windows are one list of states
    # scored for every question in shared passes.
    ("smallest-room-decides", ["roomy", "hard"], {}),
    ("smallest-room-decides-reversed", ["hard", "roomy"], {}),
    # The options fill the sequence: no window can carry any state, so this is refused. Forced
    # with an explicit budget rather than an option count, because the count that empties the room
    # differs per checkpoint and on one of them is very large.
    ("no-room-at-all", ["hard"], {"max_len": 220, "head_max_len": 512}),
    ("no-room-at-all-roomy-question", ["roomy"], {"max_len": 8, "head_max_len": 512}),
    # A tiny max_len, where the default window floor of 64 is what binds.
    ("tiny-max-len", ["roomy"], {"max_len": 96, "head_max_len": 32}),
]



def _pick_option_counts(tok, state_room, max_len, head_max_len):
    """Option counts that leave a roomy, a mildly clamped and a hard-clamped state budget.

    Found by measurement, because `state_room` is a property of the tokenizer: the same question
    leaves 102 state tokens on english and 614 on multilingual, so no literal count reaches the
    same branch on both. Resolving them here is what lets one case list cover every branch of
    `window_budget` on any checkpoint.

    `room` is NOT monotonic in the option count -- 10 options leave 332 tokens on english and 30
    leave 352, because the per-option spans are truncated at different points -- so this scans and
    takes the first count that lands in each band rather than bisecting.
    """
    size = max(64, max_len - head_max_len - 8)
    picked = {}
    # From 2, not 0: a choice question with no options at all is degenerate, and "roomy"
    # should be an ordinary question that simply leaves room.
    for options in range(2, 401, 2):
        room = state_room(tok, _window_question(options), max_len, head_max_len)
        if room <= 0:
            break
        if "roomy" not in picked and room >= size:
            picked["roomy"] = options
        elif "hard" not in picked and size >= room * 2:
            picked["hard"] = options
        elif "mild" not in picked and size > room:
            picked["mild"] = options
        if len(picked) == 3:
            break
    missing = {"roomy", "mild", "hard"} - set(picked)
    if missing:
        raise AssertionError(
            "no option count up to 400 leaves a %s state budget at max_len=%d head_max_len=%d,"
            " so the window_budget cases cannot cover every branch on this checkpoint"
            % ("/".join(sorted(missing)), max_len, head_max_len))
    return picked

def window_plan():
    """`state_room`, `window_budget` and `window_batch_cap`: how a long-state scan is sized.

    `predict_long` decodes each token window back to text and scores it as an ordinary state, so a
    window wider than the room the questions leave is re-truncated on the way in -- the tail of
    every window reaches no model while the reported span says it did. These three functions are
    what stops that, and every one of their branches is a decision a caller cannot see: the window
    they asked for may be reduced, their stride may be reduced with it, and the number of forward
    passes may change by 3x as a result.

    So the WARNINGS are recorded verbatim, not counted. They are the only thing that tells a
    caller why a scan got slower, and a port that clamped correctly but said nothing would pass a
    test that only checked the numbers.
    """
    import io
    import os
    import warnings

    from laya.common import state_room, window_batch_cap, window_budget

    rig = os.environ.get("LAYA_FIXTURE_CHECKPOINTS", DEFAULT_CHECKPOINT_ROOT)

    out = {"by": {}, "batch_cap": _window_batch_cap_cases(window_batch_cap)}
    for name in ("english", "multilingual"):
        root = os.path.join(rig, name)
        directory = os.path.join(root, "tokenizer")
        if not os.path.isfile(os.path.join(directory, "tokenizer.json")):
            out["by"][name] = {"skipped": "no tokenizer/ under %s" % root}
            continue
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(directory)
        cfg = json.load(io.open(os.path.join(root, "rl_agent_config.json"), encoding="utf-8"))
        default_max = cfg.get("max_len", 512)
        default_head = cfg.get("head_max_len", 192)

        rooms = []
        # From 1. A choice question with zero options is expressible as an internal dict here --
        # `crit: {}` -- but not through a typed API that validates its arguments, and it pins
        # nothing about `state_room` that one option does not. Recording it only produced a row no
        # port could build.
        for options in (1, 2, 5, 20, 40, 60, 100, 150):
            q = _window_question(options)
            rooms.append({
                "options": options,
                "room": state_room(tok, q, default_max, default_head),
                "room_tight": state_room(tok, q, 256, 128),
            })

        picked = _pick_option_counts(tok, state_room, default_max, default_head)

        cases = []
        for cid, wanted, kwargs in WINDOW_BUDGET_CASES:
            questions = [_window_question(picked[w]) for w in wanted]
            option_counts = [picked[w] for w in wanted]
            max_len = kwargs.get("max_len", default_max)
            head_max_len = kwargs.get("head_max_len", default_head)
            record = {"case": cid, "rooms": list(wanted), "options": list(option_counts),
                      "max_len": max_len, "head_max_len": head_max_len,
                      "window": kwargs.get("window"), "stride": kwargs.get("stride")}
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                try:
                    size, step, room = window_budget(
                        tok, questions, max_len, head_max_len,
                        window=kwargs.get("window"), stride=kwargs.get("stride"))
                    record["result"] = {"window": size, "stride": step, "room": room}
                except ValueError as refused:
                    record["error"] = str(refused)
            record["warnings"] = [str(w.message) for w in caught]
            cases.append(record)
        out["by"][name] = {"default_max_len": default_max, "default_head_max_len": default_head,
                           "state_room": rooms, "option_counts": picked, "cases": cases}

    # Every branch must actually be reached. A case list that stopped producing warnings or
    # refusals would still look healthy case by case.
    for name, entry in out["by"].items():
        if "skipped" in entry:
            continue
        warned = sum(1 for c in entry["cases"] if c["warnings"])
        refused = sum(1 for c in entry["cases"] if "error" in c)
        if warned < 4 or refused < 2:
            raise AssertionError(
                "the %s cases reach %d warning(s) and %d refusal(s); window_budget has three"
                " warning branches and two refusals, so the case list has stopped covering them"
                % (name, warned, refused))
    return out


def _window_batch_cap_cases(window_batch_cap):
    """`window_batch_cap` over a grid. Pure arithmetic, so this sweeps rather than samples.

    The function exists because capping the window multiplies the window count on exactly the
    inputs it targets, and `predict_batch(batch_size=None)` would then put every window in one
    forward pass. It caps only past a 2x blow-up, so the grid has to straddle that threshold --
    a sample that missed it would pass against a port that always capped, or never did.
    """
    cases = []
    for n_windows in (1, 2, 3, 5, 11, 29, 36, 100, 413):
        for window in (23, 43, 64, 102, 312, 504):
            for budget in (64, 312, 504):
                for batch in (None, 0, -1, 1, 8):
                    cases.append({
                        "n_windows": n_windows, "window": window, "config_budget": budget,
                        "batch_size": batch,
                        "cap": window_batch_cap(n_windows, window, budget, batch),
                    })
    capped = sum(1 for c in cases if c["cap"] is not None and not c["batch_size"])
    if capped == 0:
        raise AssertionError(
            "no grid point reached the capping branch, so these cases cannot tell a port that"
            " caps from one that returns None every time")
    return cases

#: Per-window answers crafted to decide the aggregation, per case. Real model output cannot pin
#: these rules: the deciding window has to be chosen by values the case controls, ties have to be
#: constructed, and a document long enough to produce them would take a forward pass per window.
#:
#: (case id, state recipe, questions, kwargs, per-window answers)
PREDICT_LONG_CASES = [
    # noul: the strongest window decides, carrying its own numbers so the fields stay consistent.
    ("noul-max-wins", ("repeat", 90), {"holds": {"type": "noul",
                                                  "instructions": "Does it hold?"}},
     {}, {"holds": [("noul", 0.20, 0.55), ("noul", 0.90, 0.31),
                    ("noul", 0.50, 0.77), ("noul", 0.10, 0.99)]}),
    # A TIE on P(true). Python's `max` keeps the FIRST maximal index, which is a rule a port can
    # silently get backwards and no realistic model output would expose.
    ("noul-tie-takes-the-first", ("repeat", 90),
     {"holds": {"type": "noul", "instructions": "Does it hold?"}},
     {}, {"holds": [("noul", 0.30, 0.10), ("noul", 0.90, 0.20),
                    ("noul", 0.90, 0.95), ("noul", 0.40, 0.30)]}),
    # choice and score: the most-confident window wins, which is a DIFFERENT field from noul's.
    ("choice-most-confident", ("repeat", 90),
     {"intent": {"type": "choice", "instructions": "What should we do?",
                 "criteria": {"refund": "money back", "replace": "new unit"}}},
     {}, {"intent": [("choice", "refund", 0.40), ("choice", "replace", 0.55),
                     ("choice", "refund", 0.90), ("choice", "replace", 0.50)]}),
    ("choice-tie-takes-the-first", ("repeat", 90),
     {"intent": {"type": "choice", "instructions": "What should we do?",
                 "criteria": {"refund": "money back", "replace": "new unit"}}},
     {}, {"intent": [("choice", "refund", 0.80), ("choice", "replace", 0.80)]}),
    ("score-most-confident", ("repeat", 90),
     {"grade": {"type": "score", "criteria": ["low", "mid", "high"],
                "instructions": "How bad?"}},
     {}, {"grade": [("score", 1.0, 0.30), ("score", 2.5, 0.88), ("score", 0.5, 0.40)]}),
    # Two questions in one scan, decided by DIFFERENT windows -- the case that catches a port
    # which picks one window for the whole document.
    ("two-questions-two-windows", ("repeat", 90),
     {"holds": {"type": "noul", "instructions": "Does it hold?"},
      "intent": {"type": "choice", "instructions": "What should we do?",
                 "criteria": {"refund": "money back", "replace": "new unit"}}},
     {}, {"holds": [("noul", 0.15, 0.90), ("noul", 0.95, 0.20), ("noul", 0.40, 0.50)],
          "intent": [("choice", "refund", 0.20), ("choice", "replace", 0.30),
                     ("choice", "refund", 0.99)]}),
    # The window span of the LAST window is clamped to the document, not start + budget.
    ("span-clamped-at-the-end", ("repeat", 100),
     {"holds": {"type": "noul", "instructions": "Does it hold?"}},
     {}, {"holds": [("noul", 0.1, 0.1), ("noul", 0.2, 0.2), ("noul", 0.99, 0.99)]}),
    # An explicit window and stride change the split, so the spans and the count move with them.
    ("explicit-window-and-stride", ("repeat", 90),
     {"holds": {"type": "noul", "instructions": "Does it hold?"}},
     {"window": 120, "stride": 60}, "auto"),
    ("explicit-stride-no-overlap", ("repeat", 90),
     {"holds": {"type": "noul", "instructions": "Does it hold?"}},
     {"window": 150, "stride": 150}, "auto"),
    # Short enough for one window: the scan is skipped entirely and the single-call result is
    # returned, with `windows` still written.
    ("fits-one-window", ("repeat", 3),
     {"holds": {"type": "noul", "instructions": "Does it hold?"}},
     {}, "single"),
    # A clamped window, so `batch_size=None` becomes a real cap -- recorded as the batch call
    # received it.
    ("clamped-window-caps-the-batch", ("repeat", 120),
     {"intent": {"type": "choice", "instructions": "Pick one of many.",
                 "criteria": {("opt%03d" % i): "criterion %d with several words" % i
                              for i in range(100)}}},
     {}, "auto"),
    # An explicit batch size is passed through untouched.
    ("explicit-batch-size", ("repeat", 90),
     {"holds": {"type": "noul", "instructions": "Does it hold?"}},
     {"batch_size": 2}, "auto"),
]


def _long_state(recipe):
    """A deterministic document of a controlled length, in tokens-ish."""
    kind, size = recipe
    assert kind == "repeat", kind
    words = []
    for i in range(size):
        words.append("clause%d states that item %d was billed on day %d" % (i, i % 37, i % 29))
    return ". ".join(words) + "."


def _answer(spec, index):
    """One window's answer dict, in the shape `predict_batch` returns."""
    kind = spec[0]
    if kind == "noul":
        _, noul, conf = spec
        return {"type": "noul", "noul": float(noul), "confidence": float(conf),
                "answer_confidence": float(conf), "action": {"act_probability": 0.5}}
    if kind == "choice":
        _, choice, conf = spec
        other = "replace" if choice == "refund" else "refund"
        # `confidence` deliberately DIFFERENT from `answer_confidence`, and ordered the other
        # way. A choice is chosen on `answer_confidence`; setting the two equal made a port that
        # read the wrong one indistinguishable from a correct one -- measured, a mutant swapping
        # them survived all 49 cases.
        return {"type": "choice", "choice": choice,
                "probabilities": {choice: float(conf), other: 1.0 - float(conf)},
                "confidence": round(1.0 - float(conf), 4),
                "answer_confidence": float(conf),
                "action": {"act_probability": 0.25}}
    if kind == "score":
        _, score, conf = spec
        # Same here, and for the same reason.
        return {"type": "score", "score": float(score),
                "legend": {"0": "low", "1": "mid", "2": "high"},
                "probabilities": {"0": 0.2, "1": 0.3, "2": 0.5},
                "confidence": round(1.0 - float(conf), 4),
                "answer_confidence": float(conf),
                "action": {"act_probability": 0.75}}
    raise AssertionError(kind)


def predict_long_scan():
    """`ONNXAgent.predict_long`'s windowing and aggregation, with inference stubbed out.

    The model is not what this pins. The rules are:

      * noul   -> P(true) is the MAX over windows (the statement holds if any window supports it)
      * choice -> the answer from the single most-confident window, so a localized signal is not
                  out-voted by the many neutral windows a long document is mostly made of
      * score  -> the level from the most-confident window, likewise

    and those are chosen by a DIFFERENT field per type (`noul` versus `answer_confidence`), with
    ties resolved to the FIRST maximal window because that is what Python's `max` does. None of
    that is observable from real model output: a tie has to be constructed, and a document long
    enough to produce four windows would cost four forward passes to record.

    So `predict_batch` and `system_one` are stubbed and the real `predict_long` is driven over
    them. That also makes the fixture record what the batch call RECEIVED -- the window texts and
    the batch cap -- which pins the state tokenization, the window offsets, the decode of every
    window and `window_batch_cap`, in one place, against the reference's own splitting code.

    Stubbing inference also means no hook chain is dispatched, so `evidence` stays empty and this
    is exactly the no-hooks path: `answered` false, `rewritten` false, and the question types
    resolved from `_to_internal`. That is the path the JVM port implements.
    """
    import io
    import os

    rig = os.environ.get("LAYA_FIXTURE_CHECKPOINTS", DEFAULT_CHECKPOINT_ROOT)
    out = {"by": {}}
    for name in ("english", "multilingual"):
        root = os.path.join(rig, name)
        directory = os.path.join(root, "tokenizer")
        if not os.path.isfile(os.path.join(directory, "tokenizer.json")):
            out["by"][name] = {"skipped": "no tokenizer/ under %s" % root}
            continue
        from transformers import AutoTokenizer

        from laya.onnx_agent import ONNXAgent

        tok = AutoTokenizer.from_pretrained(directory)
        cfg = json.load(io.open(os.path.join(root, "rl_agent_config.json"), encoding="utf-8"))

        cases, states, splits = [], {}, {}
        for cid, recipe, questions, kwargs, per_window in PREDICT_LONG_CASES:
            state = _long_state(recipe)
            seen = {}

            class Stub(object):
                """Everything `predict_long` touches on `self`, and nothing else."""

                def __init__(self):
                    self.tok = tok
                    self.cfg = cfg

                _to_internal = staticmethod(ONNXAgent._to_internal)

                def system_one(self, st, qs, lang=None, **kw):
                    seen["system_one"] = {"state": st}
                    answers = {}
                    for qid, qdef in qs.items():
                        kind = ONNXAgent._to_internal(qdef)["t"]
                        answers[qid] = _answer(
                            ("noul", 0.42, 0.61) if kind == "noul"
                            else ("choice", "refund", 0.61) if kind == "choice"
                            else ("score", 1.5, 0.61), 0)
                    return {"model": "laya-rl-agent-onnx", "answers": answers,
                            "usage": {"input_tokens": 11, "output_tokens": 3,
                                      "state_tokens": 7, "state_tokens_dropped": 0,
                                      "truncated": False, "truncated_questions": []}}

                def predict_batch(self, states, qs, batch_size=None, lang=None, **kw):
                    seen["windows"] = list(states)
                    seen["batch_size"] = batch_size
                    # The same arithmetic `predict_long` used to produce `states`, recorded so the
                    # port can be handed the identical (starts, budget, state length) rather than
                    # inferring them from the window texts.
                    from laya.common import encode_text, serialize_state, window_budget
                    internal = [ONNXAgent._to_internal(q) for q in qs.values()]
                    budget, step, _ = window_budget(
                        tok, internal, cfg.get("max_len", 512), cfg.get("head_max_len", 192),
                        window=kwargs.get("window"), stride=kwargs.get("stride"))
                    ids = encode_text(tok, serialize_state(state).replace(tok.mask_token, " "),
                                      add_special_tokens=False)["input_ids"]
                    starts, at = [], 0
                    while at < len(ids):
                        starts.append(at)
                        if at + budget >= len(ids):
                            break
                        at += step
                    seen["starts"] = starts
                    seen["budget"] = budget
                    seen["state_tokens"] = len(ids)
                    results = []
                    for j, _st in enumerate(states):
                        answers = {}
                        for qid, qdef in qs.items():
                            kind = ONNXAgent._to_internal(qdef)["t"]
                            if not isinstance(per_window, dict):
                                # Values that rise with the index, so the LAST window decides and
                                # the span of the final window is what gets reported.
                                conf = 0.10 + 0.05 * j
                                spec = (("noul", conf, conf) if kind == "noul"
                                        else ("choice", "refund", conf) if kind == "choice"
                                        else ("score", 1.0, conf))
                            else:
                                specs = per_window[qid]
                                spec = specs[j % len(specs)]
                            answers[qid] = _answer(spec, j)
                        # Usage designed to exercise the merge: numerics SUM, `options` is a
                        # per-question dict that must MERGE rather than be replaced, and
                        # `backend` is non-numeric so the last window wins.
                        usage = {"input_tokens": 100 + j, "output_tokens": 5,
                                 "state_tokens": 10 + j, "state_tokens_dropped": j,
                                 "truncated": bool(j % 2), "truncated_questions":
                                 (["q%d" % j] if j % 2 else []),
                                 "backend": "window-%d" % j}
                        if j % 2 == 0:
                            usage["options"] = {("q%d" % j): {"total": 3, "distinct": 2,
                                                              "tokens_per_option": None}}
                        results.append({"model": "laya-rl-agent-onnx", "answers": answers,
                                        "usage": usage})
                    seen["results"] = results
                    return results

            import warnings

            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                result = ONNXAgent.predict_long(
                    Stub(), state, questions,
                    window=kwargs.get("window"), stride=kwargs.get("stride"),
                    batch_size=kwargs.get("batch_size"))
            state_key = "%s-%d" % recipe
            states[state_key] = state
            split_key = "%s|%s|%s" % (state_key, kwargs.get("window"), kwargs.get("stride"))
            scanned = seen.get("windows")
            if scanned is not None:
                previous = splits.get(split_key)
                assert previous is None or previous == scanned, (
                    "two cases with the same state, window and stride were split differently,"
                    " which means %s is not the key it claims to be" % split_key)
                splits[split_key] = scanned
            cases.append({
                "case": cid,
                # The state and the window split live in `states` and `splits`; a case names them.
                "state_key": state_key,
                "split_key": split_key if scanned is not None else None,
                "questions": questions,
                "window": kwargs.get("window"),
                "stride": kwargs.get("stride"),
                "batch_size": kwargs.get("batch_size"),
                "batch_cap_used": seen.get("batch_size"),
                # The per-window results the reference aggregated. Recorded because the
                # aggregation is the thing under test and a model cannot be asked to produce a
                # tie or a chosen deciding window on demand.
                "per_window": seen.get("results"),
                "starts": seen.get("starts"),
                "budget": seen.get("budget"),
                "state_tokens": seen.get("state_tokens"),
                "single_call": "system_one" in seen,
                "result": result,
                "warnings": [str(w.message) for w in caught],
            })

        # `states` and `splits` are what the cases reference. The split is the reference's own
        # window list -- the proof that the token split, the per-window decode and the batch cap
        # all match, independent of the aggregation the cases assert on.
        out["by"][name] = {"max_len": cfg.get("max_len", 512),
                           "head_max_len": cfg.get("head_max_len", 192),
                           "states": states, "splits": splits, "cases": cases}

    # The rules have to be REACHED. A case list that stopped constructing ties, or stopped
    # producing more than one window, would still compare clean case by case.
    for name, entry in out["by"].items():
        if "skipped" in entry:
            continue
        multi = sum(1 for c in entry["cases"] if not c["single_call"])
        split_sizes = [len(entry["splits"][c["split_key"]])
                       for c in entry["cases"] if c["split_key"]]
        spans = sum(1 for c in entry["cases"]
                    for a in c["result"]["answers"].values() if "window" in a)
        capped = sum(1 for c in entry["cases"] if c["batch_cap_used"])
        # ...and the scans have to produce several windows each, or the aggregation has nothing
        # to choose between.
        if multi < 8 or spans < 8 or capped < 1 or min(split_sizes or [0]) < 3:
            raise AssertionError(
                "the %s cases reach %d multi-window scans, %d window attributions and %d capped"
                " batches; this family exists to pin those" % (name, multi, spans, capped))
    return out

#: (case id, answers, min_confidence). The gate's whole contract is observable from the payload
#: it writes, so each case records the answer dicts before and after.
CONFIDENCE_CASES = [
    # The no-op contract. An ungated call must return EXACTLY the payload it returned before --
    # no `abstention`, no `abstention_threshold`, no flag -- because the PRESENCE of the field is
    # what tells a caller the gate ran.
    ("ungated-writes-nothing", [("q", "choice", 0.7, 0.5, 2)], None),
    ("ungated-with-several", [("a", "choice", 0.9, 0.8, 3), ("b", "noul", 0.4, 0.4, 2)], None),
    # A scalar threshold.
    ("scalar-abstains", [("q", "choice", 0.7, 0.5, 2)], 0.8),
    ("scalar-passes", [("q", "choice", 0.9, 0.5, 2)], 0.8),
    ("scalar-exactly-at-threshold", [("q", "choice", 0.8, 0.5, 2)], 0.8),
    # 0.0 WAS set, so states are reported -- and nothing can fall below it, so every answer with
    # a usable confidence reads `passed`. The threshold echo is what distinguishes that from a
    # real pass at a real threshold.
    ("scalar-zero-reports-passed", [("q", "choice", 0.7, 0.5, 2)], 0.0),
    ("scalar-one-abstains-everything", [("q", "choice", 0.99, 0.9, 2)], 1.0),
    # `answer_confidence` first, `confidence` only as a fallback -- a DIFFERENT quantity on a
    # different scale, so a port that reads the wrong one gates at the wrong number.
    ("falls-back-to-confidence", [("q", "choice", None, 0.3, 2)], 0.5),
    ("prefers-answer-confidence", [("q", "choice", 0.9, 0.1, 2)], 0.5),
    # No usable number is NOT a pass and NOT a flag: the gate ran and could not decide.
    ("no-usable-confidence", [("q", "choice", None, None, 2)], 0.5),
    ("nan-is-not-a-confidence", [("q", "choice", "nan", "nan", 2)], 0.5),
    ("bool-is-not-a-confidence", [("q", "choice", True, None, 2)], 0.5),
    # Per-bucket thresholds: one number does not transfer across option counts.
    ("map-by-bucket", [("two", "choice", 0.7, 0.5, 2), ("five", "choice", 0.7, 0.5, 5)],
     {"choice:2": 0.9, "choice:3-5": 0.1}),
    ("map-default-for-unnamed-bucket", [("q", "choice", 0.7, 0.5, 12)],
     {"choice:2": 0.9, "default": 0.95}),
    ("map-unnamed-bucket-no-default", [("q", "choice", 0.7, 0.5, 12)], {"choice:2": 0.9}),
    ("map-noul-bucket", [("q", "noul", 0.6, 0.6, 2)], {"noul:2": 0.8}),
    ("map-score-bucket", [("q", "score", 0.6, 0.6, 7)], {"score:6-10": 0.8}),
    # A previously-flagged answer that now clears the bar must have the flag REMOVED, not left.
    ("reflagging-clears-a-stale-flag", [("q", "choice", 0.9, 0.5, 2)], 0.5),
]


def _conf_answer(qtype, answer_confidence, confidence, options):
    """One answer dict in the shape `predict` returns."""
    def number(v):
        return float("nan") if v == "nan" else v
    probabilities = {str(i): round(1.0 / options, 6) for i in range(options)}
    answer = {"type": qtype, "probabilities": probabilities,
              "action": {"act_probability": 0.5}}
    if qtype == "choice":
        answer["choice"] = "0"
    elif qtype == "score":
        answer["score"] = 1.0
        answer["legend"] = {str(i): "level %d" % i for i in range(options)}
    else:
        answer["noul"] = 0.6
    if answer_confidence is not None:
        answer["answer_confidence"] = number(answer_confidence)
    if confidence is not None:
        answer["confidence"] = number(confidence)
    return answer


def confidence_gate():
    """`laya.confidence`: which number the gate reads, and what it writes.

    The gate is a policy, and a policy whose application cannot be observed is not one. Its whole
    contract is the payload it writes, so each case records the answers BEFORE and AFTER, and the
    cases are chosen so a port that reads the wrong field or writes the wrong state differs
    somewhere:

      * `answer_confidence` is the quantity temperature scaling fits; `confidence` is normalized
        entropy, a different quantity on a different scale. The gate reads the first and falls
        back to the second, so `prefers-answer-confidence` and `falls-back-to-confidence` differ
        only in which field is present and must give different thresholds' worth of behaviour.
      * an UNSET threshold writes nothing at all -- the presence of `abstention` is how a caller
        tells "this run had no gate" from "this answer cleared the gate", so a port that writes
        a sentinel for the unconfigured case breaks that distinction for every caller.
      * `0.0` IS a threshold that was set. Nothing can fall below it, so every answer with a
        usable number reads `passed`, and the echoed threshold is what distinguishes that from a
        real pass at a real bar.
      * a bool and a NaN are not confidences. Both give "no usable number", which the gate
        reports as `unevaluated` -- not as a pass, which is the same lie as reporting it as a flag.
    """
    import copy
    import math
    import math

    from laya.confidence import GATE_STATES, apply_confidence_gate, check_min_confidence

    cases = []
    for cid, answers, threshold in CONFIDENCE_CASES:
        payload = {qid: _conf_answer(t, ac, c, n) for qid, t, ac, c, n in answers}
        if cid == "reflagging-clears-a-stale-flag":
            # A result dict reused from an earlier, stricter run.
            for a in payload.values():
                a["low_confidence"] = True
        before = copy.deepcopy(payload)
        validated = None if threshold is None else check_min_confidence(threshold)
        results = [{"model": "laya-rl-agent-onnx", "answers": payload, "usage": {}}]
        apply_confidence_gate(results, validated)

        def clean(d):
            # NaN does not survive JSON, and recording it as null would lose the distinction
            # between "absent" and "not a number" -- which is exactly what this family tests.
            out = {}
            for k, v in d.items():
                if isinstance(v, float) and math.isnan(v):
                    out[k] = "__nan__"
                elif isinstance(v, dict):
                    out[k] = clean(v)
                else:
                    out[k] = v
            return out

        cases.append({
            "case": cid,
            "min_confidence": threshold,
            "before": {q: clean(a) for q, a in before.items()},
            "after": {q: clean(a) for q, a in results[0]["answers"].items()},
        })

    # Validation is part of the contract: a threshold outside [0,1], a bool, or an empty map is
    # refused, and the message is what a caller sees.
    refusals = []
    for bad in (1.5, -0.1, True, "0.5", float("nan"), {}, {"choice:2": 2.0}, {1: 0.5}):
        try:
            check_min_confidence(bad)
            refusals.append({"input": repr(bad), "error": None})
        except (ValueError, TypeError) as problem:
            refusals.append({"input": repr(bad), "error": str(problem)})

    gated = sum(1 for c in cases if any("abstention" in a for a in c["after"].values()))
    if gated < 12 or len(GATE_STATES) != 3:
        raise AssertionError(
            "only %d case(s) reach a gated answer across %d state(s); this family exists to pin"
            " the three states and the no-op" % (gated, len(GATE_STATES)))
    return {"states": list(GATE_STATES), "cases": cases, "refusals": refusals}


def jev_confidence():
    """`laya.confidence.jev_confidence` over the shared `JEV_CASES` corpus plus overflow rescale.

    Imports `JEV_CASES` from `laya-dotnet/tools/confidence_cases.py` so the corpus stays shared
    across ports. Non-finite floats are encoded as the strings `"nan"`, `"inf"` and `"-inf"` so
    the fixture is strict JSON.
    """
    import importlib.util
    import math

    from laya.confidence import jev_confidence as py_jev_confidence

    corpus_path = os.path.join(REPO, "laya-dotnet", "tools", "confidence_cases.py")
    spec = importlib.util.spec_from_file_location("_laya_confidence_cases", corpus_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    extra = [
        {"name": "overflow-sum-choice-even",
         "answer": {"type": "choice", "probabilities": {"a": 1e308, "b": 1e308}},
         "typed": True},
        {"name": "overflow-sum-choice-skewed",
         "answer": {"type": "choice", "probabilities": {"a": 1e308, "b": 1e307, "c": 1e307}},
         "typed": True},
        {"name": "overflow-sum-score",
         "answer": {"type": "score", "probabilities": {"0": 1e308, "1": 1e308, "2": 1e307}},
         "typed": True},
    ]

    def clean(value):
        if isinstance(value, float):
            if math.isnan(value):
                return "nan"
            if math.isinf(value):
                return "inf" if value > 0 else "-inf"
            return value
        if isinstance(value, dict):
            return {k: clean(v) for k, v in value.items()}
        if isinstance(value, list):
            return [clean(v) for v in value]
        return value

    cases = []
    for entry in list(mod.JEV_CASES) + extra:
        result = py_jev_confidence(entry["answer"])
        cases.append({
            "name": entry["name"],
            "typed": entry["typed"],
            "answer": clean(entry["answer"]),
            "expected": result,
        })
    return {"cases": cases}

#: Mirrored from `laya.structured` so the case lists below can be built at import time, which
#: keeping this script's `laya` imports inside the builders requires. `structured()` asserts them
#: against the reference, so a change there fails the generator rather than silently recording a
#: boundary case that is no longer on the boundary.
STRUCTURED_MAX_PROPERTIES = 32
STRUCTURED_MAX_OPTIONS = 32
STRUCTURED_MAX_SCORE_LEVELS = 10


def _sd_answer(kind, **kw):
    """One answer dict in the shape `predict` returns, with only the fields `_project` reads.

    `action` and `legend` are carried because the Java side's typed `Answer` records require
    them, not because the projection looks at either.
    """
    answer = {"type": kind,
              "confidence": kw.get("confidence", 0.6),
              "answer_confidence": kw.get("answer_confidence", 0.7),
              "action": {"act_probability": kw.get("act", 0.2)}}
    if kind == "choice":
        answer["choice"] = kw["choice"]
        answer["probabilities"] = kw.get("probabilities", {})
    elif kind == "score":
        answer["score"] = kw["score"]
        answer["probabilities"] = kw.get("probabilities", {})
        answer["legend"] = kw.get("legend", {})
    else:
        answer["noul"] = kw["noul"]
    if kw.get("low_confidence"):
        answer["low_confidence"] = True
    return answer


def _sd_enum(values, **extra):
    prop = {"enum": list(values)}
    prop.update(extra)
    return prop


#: `schema -> questions`. Each case is the schema and nothing else: what is recorded is what
#: `questions_from_json_schema` makes of it, including the generated instruction wording and the
#: criteria ORDER, which is positional in laya and therefore part of the question.
STRUCTURED_SCHEMAS = [
    ("enum-is-a-choice",
     {"type": "object", "properties": {"dept": _sd_enum(["billing", "support", "sales"])}}),
    ("enum-of-numbers-keeps-its-values",
     {"type": "object", "properties": {"code": _sd_enum([10, 20, 30])}}),
    ("enum-with-a-null-branch",
     {"type": "object", "properties": {"tier": _sd_enum(["gold", None])}}),
    ("const-is-a-one-option-choice",
     {"type": "object", "properties": {"kind": {"const": "refund"}}}),
    # `{"const": None}` is a KEY THAT IS PRESENT WITH A NULL VALUE, not an absent key. A port
    # testing `prop.get("const") is not None` drops this field into the "unsupported schema"
    # branch instead of asking about it.
    ("const-null-is-still-a-const",
     {"type": "object", "properties": {"kind": {"const": None}}}),
    ("boolean-is-a-noul",
     {"type": "object", "properties": {"needs_human": {"type": "boolean"}}}),
    # An enum of the two booleans is a noul, not a two-option choice: the head would be asked a
    # choice question about a boolean.
    ("enum-of-booleans-is-a-noul",
     {"type": "object", "properties": {"flag": _sd_enum([True, False])}}),
    # Only a two-valued boolean enum is a noul. A const false has one value and is a one-option
    # choice: planned as a noul, its answer could come back true, a value the schema forbids.
    ("const-false-is-a-one-option-choice",
     {"type": "object", "properties": {"off": {"const": False}}}),
    # A boolean inside a mixed enum is labelled with its JSON spelling, "true", not Python's
    # str(True), so a label is the same string in every port.
    ("mixed-enum-labels-a-boolean-as-json",
     {"type": "object", "properties": {"ans": _sd_enum([True, "maybe"])}}),
    ("integer-is-a-score",
     {"type": "object", "properties": {"urgency": {"type": "integer",
                                                   "minimum": 1, "maximum": 5}}}),
    ("number-with-integer-bounds-is-a-score",
     {"type": "object", "properties": {"n": {"type": "number", "minimum": 0, "maximum": 2}}}),
    ("score-from-zero",
     {"type": "object", "properties": {"n": {"type": "integer", "minimum": 0, "maximum": 3}}}),
    ("score-with-a-negative-minimum",
     {"type": "object", "properties": {"n": {"type": "integer", "minimum": -2, "maximum": 2}}}),
    ("score-of-one-level",
     {"type": "object", "properties": {"n": {"type": "integer", "minimum": 7, "maximum": 7}}}),
    # Out-of-int64 score bounds (#1740): a port that narrows bounds via `longValue()` silently
    # truncates 2**64..2**64+2 to 0..2 and wraps ranges straddling int64 min/max.
    ("score-with-bounds-beyond-uint64",
     {"type": "object", "properties": {"huge": {"type": "integer",
                                                "minimum": 2**64, "maximum": 2**64 + 2}}}),
    ("score-straddling-int64-min",
     {"type": "object", "properties": {"neg": {"type": "integer",
                                               "minimum": -(2**63) - 1, "maximum": -(2**63) + 1}}}),
    ("score-straddling-int64-max",
     {"type": "object", "properties": {"pos": {"type": "integer",
                                               "minimum": 2**63 - 1, "maximum": 2**63 + 1}}}),
    # An EMPTY description means "generate one", matching the reference's `description or ...`.
    # A port returning it unchanged asks a question with no instructions at all -- and a port
    # that returned the generated text for a NON-empty one would be caught by the case below,
    # not by this one. Measured: a mutant dropping the emptiness test survived.
    ("an-empty-description-generates-the-instruction",
     {"type": "object", "properties": {
         "dept": _sd_enum(["billing", "support"], description=""),
         "ok": {"type": "boolean", "description": ""},
         "n": {"type": "integer", "minimum": 1, "maximum": 3, "description": ""}}}),
    ("description-replaces-the-generated-instruction",
     {"type": "object", "properties": {
         "dept": _sd_enum(["billing", "support"], description="Which desk owns this?"),
         "ok": {"type": "boolean", "description": "Is the customer satisfied?"},
         "n": {"type": "integer", "minimum": 1, "maximum": 3,
               "description": "How loud is the complaint?"}}}),
    # pydantic v2 renders `Optional[X]` as a two-branch anyOf with no top-level type.
    ("anyof-optional-is-unwrapped",
     {"type": "object", "properties": {
         "dept": {"anyOf": [_sd_enum(["billing", "support"]), {"type": "null"}],
                  "description": "pick a desk"}}}),
    ("oneof-optional-is-unwrapped",
     {"type": "object", "properties": {
         "n": {"oneOf": [{"type": "integer", "minimum": 1, "maximum": 4}, {"type": "null"}]}}}),
    # `anyOf or oneOf`, so a FALSY `anyOf` falls through to `oneOf` -- and in Python falsy is
    # not "absent": an empty list, an empty object, an empty string and a zero are all falsy and
    # all fall through. A port spelling the test as a null check, or as "not a list", sends the
    # empty-list case to `oneOf` by accident and the empty-OBJECT case there too while refusing
    # a truthy non-array that should have reached `got 0`. Measured: a mutant that dropped the
    # emptiness test survived the whole suite, because nothing asked.
    ("falsy-anyof-falls-through-to-oneof",
     {"type": "object", "properties": {
         "a": {"anyOf": [], "oneOf": [{"type": "boolean"}, {"type": "null"}]},
         "b": {"anyOf": {}, "oneOf": [_sd_enum(["x", "y"]), {"type": "null"}]},
         "c": {"anyOf": "", "oneOf": [{"type": "integer", "minimum": 2, "maximum": 4},
                                      {"type": "null"}]},
         "d": {"anyOf": 0, "oneOf": [{"type": "boolean"}, {"type": "null"}]},
         "e": {"anyOf": False, "oneOf": [{"type": "boolean"}, {"type": "null"}]},
         "f": {"anyOf": None, "oneOf": [{"type": "boolean"}, {"type": "null"}]}}}),
    # The outer description is carried onto the branch only when the branch has none.
    ("anyof-branch-keeps-its-own-description",
     {"type": "object", "properties": {
         "dept": {"anyOf": [_sd_enum(["a", "b"], description="the branch's"), {"type": "null"}],
                  "description": "the outer one"}}}),
    ("nullable-type-list-is-unwrapped",
     {"type": "object", "properties": {"dept": {"type": ["string", "null"],
                                                "enum": ["billing", "support"]}}}),
    ("nullable-integer-type-list",
     {"type": "object", "properties": {"n": {"type": ["integer", "null"],
                                             "minimum": 0, "maximum": 3}}}),
    # pydantic v1 wraps a described `$ref` in a one-item allOf; the outer keys win.
    ("allof-of-one-is-unwrapped-outer-keys-on-top",
     {"type": "object",
      "properties": {"dept": {"allOf": [{"$ref": "#/$defs/Desk"}], "description": "the field's"}},
      "$defs": {"Desk": _sd_enum(["billing", "support"], description="An enumeration.")}}),
    # "Outer keys on top" is only observable when the one-item `allOf` member and the outer
    # object SHARE a key. With a bare `$ref` member they never do, so a port that let the member
    # win passed that case -- measured, by a mutant that swapped the two and survived.
    ("allof-of-one-inline-outer-keys-win",
     {"type": "object", "properties": {
         "dept": {"allOf": [_sd_enum(["a", "b"], description="the branch's")],
                  "description": "the field's"}}}),
    # The same rule for `$ref`: the property's own keys sit on top of the definition's, so a
    # sibling `maximum` narrows the definition's range rather than being ignored.
    ("ref-sibling-keys-beat-the-definition",
     {"type": "object", "properties": {"n": {"$ref": "#/$defs/Scale", "maximum": 1}},
      "$defs": {"Scale": {"type": "integer", "minimum": 0, "maximum": 3}}}),
    # The definition's own description is DROPPED: pydantic fills it from the enum's docstring,
    # which describes the type rather than asking about this field.
    ("ref-into-defs-drops-the-definition-description",
     {"type": "object", "properties": {"dept": {"$ref": "#/$defs/Desk"}},
      "$defs": {"Desk": _sd_enum(["billing", "support"], description="An enumeration.")}}),
    ("ref-into-definitions-draft-07",
     {"type": "object", "properties": {"dept": {"$ref": "#/definitions/Desk"}},
      "definitions": {"Desk": _sd_enum([1, 2, 3])}}),
    # A $ref name escapes '/' as '~1' and '~' as '~0' (RFC 6901), decoded '~1' first, so '~01'
    # names '~1' and not '/'.
    ("ref-pointer-token-unescapes-a-slash",
     {"type": "object", "properties": {"p": {"$ref": "#/$defs/a~1b"}},
      "$defs": {"a/b": _sd_enum(["a", "b"])}}),
    ("ref-pointer-token-unescapes-a-tilde",
     {"type": "object", "properties": {"p": {"$ref": "#/definitions/a~0b"}},
      "definitions": {"a~b": _sd_enum(["c", "d"])}}),
    ("ref-pointer-token-decodes-tilde-one-first",
     {"type": "object", "properties": {"p": {"$ref": "#/$defs/~01"}},
      "$defs": {"~1": _sd_enum(["x", "y"]), "/": _sd_enum(["slash", "other"])}}),
    ("ref-with-a-sibling-description",
     {"type": "object",
      "properties": {"dept": {"$ref": "#/$defs/Desk", "description": "the field's"}},
      "$defs": {"Desk": _sd_enum(["billing", "support"])}}),
    # A `$ref` the definition itself carries is an alias, followed by the caller's loop.
    ("ref-alias-chain",
     {"type": "object", "properties": {"dept": {"$ref": "#/$defs/Alias"}},
      "$defs": {"Alias": {"$ref": "#/$defs/Desk"}, "Desk": _sd_enum(["billing", "support"])}}),
    ("top-level-type-may-be-absent",
     {"properties": {"ok": {"type": "boolean"}}}),
    # Property order is the question order, and the criteria order is the option order.
    ("property-order-is-preserved",
     {"type": "object", "properties": {
         "zebra": {"type": "boolean"}, "alpha": _sd_enum(["z", "a", "m"]),
         "middle": {"type": "integer", "minimum": 0, "maximum": 1}}}),
    ("max-options-boundary",
     {"type": "object", "properties": {"c": _sd_enum([str(i) for i in range(STRUCTURED_MAX_OPTIONS)])}}),
    ("max-score-levels-boundary",
     {"type": "object", "properties": {"n": {"type": "integer", "minimum": 1,
                                             "maximum": STRUCTURED_MAX_SCORE_LEVELS}}}),
    ("max-properties-boundary",
     {"type": "object",
      "properties": {"p%02d" % i: {"type": "boolean"} for i in range(STRUCTURED_MAX_PROPERTIES)}}),
]

#: `answers -> schema values`. The schema is carried with each case because the projection is a
#: function of BOTH: a choice maps back through its options and a score adds its `minimum`.
STRUCTURED_PROJECTIONS = [
    # The schema VALUE, not the label the model answered with. A port returning the label is
    # indistinguishable here for a string enum and wrong for every other value type.
    ("choice-returns-the-value-not-the-label",
     {"type": "object", "properties": {"code": _sd_enum([10, 20, 30])}},
     {"code": _sd_answer("choice", choice="20",
                         probabilities={"10": 0.1, "20": 0.8, "30": 0.1})}),
    ("choice-value-and-label-coincide-for-a-string-enum",
     {"type": "object", "properties": {"dept": _sd_enum(["billing", "support"])}},
     {"dept": _sd_answer("choice", choice="support",
                         probabilities={"billing": 0.3, "support": 0.7})}),
    ("const-projects-to-the-const-value",
     {"type": "object", "properties": {"kind": {"const": 7}}},
     {"kind": _sd_answer("choice", choice="7", probabilities={"7": 1.0})}),
    ("choice-null-value",
     {"type": "object", "properties": {"tier": _sd_enum(["gold", None])}},
     {"tier": _sd_answer("choice", choice="null",
                         probabilities={"gold": 0.2, "null": 0.8})}),
    # A JSON null choice is the null option's label, not an answer naming no option: Python's
    # `_choice_label(None)` is "null", so a port reading the label as a raw string drops it.
    ("choice-json-null-selects-the-null-option",
     {"type": "object", "properties": {"tier": _sd_enum(["gold", None])}},
     {"tier": _sd_answer("choice", choice=None,
                         probabilities={"gold": 0.2, "null": 0.8})}),
    # A label no option carries is omitted from the values rather than raising or passing the
    # raw label through -- the model is constrained to the options, so this is a contract for a
    # hand-built answer, and the label is a value the schema forbids.
    ("choice-unknown-label-is-omitted",
     {"type": "object", "properties": {"code": _sd_enum([10, 20])}},
     {"code": _sd_answer("choice", choice="99", probabilities={"10": 0.5, "20": 0.5})}),
    ("const-false-projects-to-false",
     {"type": "object", "properties": {"off": {"const": False}}},
     {"off": _sd_answer("choice", choice="false", probabilities={"false": 1.0})}),
    ("mixed-enum-true-label-projects-to-the-boolean",
     {"type": "object", "properties": {"ans": _sd_enum([True, "maybe"])}},
     {"ans": _sd_answer("choice", choice="true", probabilities={"true": 0.9, "maybe": 0.1})}),
    # argmax over the probabilities, plus `minimum`. `score` itself is ignored when they exist,
    # and it is set here to a level that disagrees so a port reading it is caught.
    ("score-is-argmax-plus-minimum",
     {"type": "object", "properties": {"urgency": {"type": "integer",
                                                   "minimum": 1, "maximum": 5}}},
     {"urgency": _sd_answer("score", score=0.9,
                            probabilities={"0": 0.1, "1": 0.1, "2": 0.6, "3": 0.1, "4": 0.1})}),
    ("score-argmax-with-a-zero-minimum",
     {"type": "object", "properties": {"n": {"type": "integer", "minimum": 0, "maximum": 3}}},
     {"n": _sd_answer("score", score=0.0,
                      probabilities={"0": 0.1, "1": 0.2, "2": 0.1, "3": 0.6})}),
    ("score-argmax-with-a-negative-minimum",
     {"type": "object", "properties": {"n": {"type": "integer", "minimum": -2, "maximum": 2}}},
     {"n": _sd_answer("score", score=4.0,
                      probabilities={"0": 0.6, "1": 0.1, "2": 0.1, "3": 0.1, "4": 0.1})}),
    # Exact projection when minimum or minimum + idx lies outside signed 64-bit range (#1740).
    ("score-projection-beyond-uint64",
     {"type": "object", "properties": {"huge": {"type": "integer",
                                                "minimum": 2**64, "maximum": 2**64 + 2}}},
     {"huge": _sd_answer("score", score=0.0,
                         probabilities={"0": 0.1, "1": 0.2, "2": 0.7})}),
    ("score-projection-straddling-int64-min-to-long",
     {"type": "object", "properties": {"neg": {"type": "integer",
                                               "minimum": -(2**63) - 1, "maximum": -(2**63) + 1}}},
     {"neg": _sd_answer("score", score=1.0,
                        probabilities={"0": 0.1, "1": 0.8, "2": 0.1})}),
    ("score-projection-straddling-int64-max-to-bigint",
     {"type": "object", "properties": {"pos": {"type": "integer",
                                               "minimum": 2**63 - 1, "maximum": 2**63 + 1}}},
     {"pos": _sd_answer("score", score=2.0, probabilities={})}),
    # A tie takes the FIRST level, because `max` over the index range keeps the earliest.
    ("score-argmax-tie-takes-the-first-level",
     {"type": "object", "properties": {"n": {"type": "integer", "minimum": 1, "maximum": 3}}},
     {"n": _sd_answer("score", score=2.0, probabilities={"0": 0.4, "1": 0.4, "2": 0.2})}),
    # With no probabilities the fallback rounds `score`, which is already a 0-based LEVEL INDEX
    # -- so `minimum` is added once and never subtracted first.
    ("score-without-probabilities-rounds",
     {"type": "object", "properties": {"n": {"type": "integer", "minimum": 3, "maximum": 7}}},
     {"n": _sd_answer("score", score=2.4, probabilities={})}),
    # Python's `round` is half to EVEN. `Math.round` is half up and gives 3 here.
    ("score-without-probabilities-rounds-half-to-even",
     {"type": "object", "properties": {"n": {"type": "integer", "minimum": -2, "maximum": 2}}},
     {"n": _sd_answer("score", score=2.5, probabilities={})}),
    ("score-without-probabilities-rounds-half-to-even-odd-case",
     {"type": "object", "properties": {"n": {"type": "integer", "minimum": -2, "maximum": 2}}},
     {"n": _sd_answer("score", score=1.5, probabilities={})}),
    # A level index outside the field's own levels is omitted, just as an unknown choice label is:
    # returning `minimum + idx` unchecked would hand back a value the schema forbids.
    ("score-level-past-maximum-is-omitted",
     {"type": "object", "properties": {"n": {"type": "integer", "minimum": 1, "maximum": 3}}},
     {"n": _sd_answer("score", score=99.0, probabilities={})}),
    ("score-negative-level-is-omitted",
     {"type": "object", "properties": {"n": {"type": "integer", "minimum": 1, "maximum": 3}}},
     {"n": _sd_answer("score", score=-2.0, probabilities={})}),
    ("score-oversized-probabilities-past-levels-is-omitted",
     {"type": "object", "properties": {"n": {"type": "integer", "minimum": 1, "maximum": 3}}},
     {"n": _sd_answer("score", score=4.0,
                      probabilities={"0": 0.05, "1": 0.05, "2": 0.05, "3": 0.05, "4": 0.8})}),
    # Exactly 0.5 is TRUE: the comparison is `>=`, so a port spelling it `>` flips this one case
    # and no other.
    ("noul-exactly-half-is-true",
     {"type": "object", "properties": {"ok": {"type": "boolean"}}},
     {"ok": _sd_answer("noul", noul=0.5)}),
    ("noul-just-below-half-is-false",
     {"type": "object", "properties": {"ok": {"type": "boolean"}}},
     {"ok": _sd_answer("noul", noul=0.49999999999999994)}),
    ("noul-true",
     {"type": "object", "properties": {"ok": {"type": "boolean"}}},
     {"ok": _sd_answer("noul", noul=0.93)}),
    # A flagged answer is NULL, whatever it said. Null, not absent: the field was asked.
    ("low-confidence-choice-is-null",
     {"type": "object", "properties": {"dept": _sd_enum(["billing", "support"])}},
     {"dept": _sd_answer("choice", choice="support", low_confidence=True,
                         probabilities={"billing": 0.3, "support": 0.7})}),
    ("low-confidence-score-is-null",
     {"type": "object", "properties": {"n": {"type": "integer", "minimum": 1, "maximum": 3}}},
     {"n": _sd_answer("score", score=1.0, low_confidence=True,
                      probabilities={"0": 0.2, "1": 0.7, "2": 0.1})}),
    ("low-confidence-noul-is-null",
     {"type": "object", "properties": {"ok": {"type": "boolean"}}},
     {"ok": _sd_answer("noul", noul=0.93, low_confidence=True)}),
    # An ABSENT answer is absent from the values. Different from a flagged one, which is null:
    # "the model was not asked" and "the model was not believed" are not the same outcome.
    ("an-unanswered-field-is-omitted-not-null",
     {"type": "object", "properties": {"dept": _sd_enum(["billing", "support"]),
                                       "ok": {"type": "boolean"}}},
     {"ok": _sd_answer("noul", noul=0.8)}),
    ("every-kind-at-once",
     {"type": "object", "properties": {
         "dept": _sd_enum(["billing", "support"]),
         "urgency": {"type": "integer", "minimum": 1, "maximum": 5},
         "needs_human": {"type": "boolean"}}},
     {"dept": _sd_answer("choice", choice="billing",
                         probabilities={"billing": 0.9, "support": 0.1}),
      "urgency": _sd_answer("score", score=3.0,
                            probabilities={"0": 0.0, "1": 0.1, "2": 0.1, "3": 0.7, "4": 0.1}),
      "needs_human": _sd_answer("noul", noul=0.2)}),
    # Unusable numeric payloads (non-finite floats, null probabilities, non-canonical or
    # out-of-range probability keys) omit the field rather than raising or projecting a bogus value.
    ("noul-nan-is-omitted",
     {"type": "object", "properties": {"ok": {"type": "boolean"}}},
     {"ok": _sd_answer("noul", noul=float("nan"))}),
    ("noul-posinf-is-omitted",
     {"type": "object", "properties": {"ok": {"type": "boolean"}}},
     {"ok": _sd_answer("noul", noul=float("inf"))}),
    ("noul-neginf-is-omitted",
     {"type": "object", "properties": {"ok": {"type": "boolean"}}},
     {"ok": _sd_answer("noul", noul=float("-inf"))}),
    ("score-nan-without-probabilities-is-omitted",
     {"type": "object", "properties": {"n": {"type": "integer", "minimum": 1, "maximum": 3}}},
     {"n": _sd_answer("score", score=float("nan"), probabilities={})}),
    ("score-posinf-without-probabilities-is-omitted",
     {"type": "object", "properties": {"n": {"type": "integer", "minimum": 1, "maximum": 3}}},
     {"n": _sd_answer("score", score=float("inf"), probabilities={})}),
    ("score-neginf-without-probabilities-is-omitted",
     {"type": "object", "properties": {"n": {"type": "integer", "minimum": 1, "maximum": 3}}},
     {"n": _sd_answer("score", score=float("-inf"), probabilities={})}),
    ("score-nan-probability-is-omitted",
     {"type": "object", "properties": {"n": {"type": "integer", "minimum": 1, "maximum": 3}}},
     {"n": _sd_answer("score", score=0.0,
                      probabilities={"0": 0.8, "1": float("nan"), "2": 0.2})}),
    ("score-inf-probability-is-omitted",
     {"type": "object", "properties": {"n": {"type": "integer", "minimum": 1, "maximum": 3}}},
     {"n": _sd_answer("score", score=0.0,
                      probabilities={"0": 0.8, "1": float("inf"), "2": 0.2})}),
    ("score-null-probability-is-omitted",
     {"type": "object", "properties": {"n": {"type": "integer", "minimum": 1, "maximum": 3}}},
     {"n": _sd_answer("score", score=0.0,
                      probabilities={"0": 0.8, "1": None, "2": 0.2})}),
    # Sparse canonical integer keys: "1" is absent, so argmax runs over {0, 2} and picks 2.
    ("score-sparse-probability-keys",
     {"type": "object", "properties": {"n": {"type": "integer", "minimum": 1, "maximum": 3}}},
     {"n": _sd_answer("score", score=0.0, probabilities={"0": 0.1, "2": 0.9})}),
    # Non-canonical keys ("01", " 1", "+1") are ignored; with no canonical keys left, omit.
    ("score-non-canonical-probability-keys-only-is-omitted",
     {"type": "object", "properties": {"n": {"type": "integer", "minimum": 1, "maximum": 3}}},
     {"n": _sd_answer("score", score=1.0,
                      probabilities={"01": 0.9, " 1": 0.05, "+1": 0.05})}),
    # A negative canonical integer key IS an index, wins argmax, and fails 0 <= idx < levels.
    ("score-negative-canonical-probability-key-is-omitted",
     {"type": "object", "properties": {"n": {"type": "integer", "minimum": 1, "maximum": 3}}},
     {"n": _sd_answer("score", score=0.0, probabilities={"-1": 0.9, "0": 0.1})}),
    # Sparse out-of-order tie: earliest numerical index wins regardless of insertion order.
    ("score-sparse-tie-takes-earliest-index",
     {"type": "object", "properties": {"n": {"type": "integer", "minimum": 1, "maximum": 3}}},
     {"n": _sd_answer("score", score=2.0, probabilities={"2": 0.5, "0": 0.5})}),
]

#: Every schema the mapping refuses, and the message a caller reads. The message is the contract
#: here: it names the path, which is the only thing that makes a 32-field schema debuggable.
STRUCTURED_REFUSALS = [
    # A boolean repeated is a duplicate label, not a noul: only two distinct booleans are one.
    ("enum-of-one-boolean-twice",
     {"type": "object", "properties": {"flag": _sd_enum([True, True])}}),
    # Only an array of object schemas is an Optional[...] wrapper. A boolean schema or a null
    # branch is not dropped to leave one real branch: the whole union is unsupported.
    ("anyof-with-a-boolean-schema-branch",
     {"type": "object", "properties": {"x": {"anyOf": [_sd_enum(["a", "b"]), True]}}}),
    ("oneof-with-a-null-literal-branch",
     {"type": "object", "properties": {"x": {"oneOf": [_sd_enum(["a", "b"]), None]}}}),
    ("free-string", {"type": "object", "properties": {"note": {"type": "string"}}}),
    ("array", {"type": "object",
               "properties": {"tags": {"type": "array", "items": {"type": "string"}}}}),
    ("nested-object", {"type": "object",
                       "properties": {"inner": {"type": "object",
                                                "properties": {"a": {"type": "boolean"}}}}}),
    ("union-of-two-real-types",
     {"type": "object", "properties": {"x": {"anyOf": [{"type": "string"},
                                                       {"type": "integer"}]}}}),
    ("union-of-null-only",
     {"type": "object", "properties": {"x": {"anyOf": [{"type": "null"}]}}}),
    ("oneof-of-two-real-types",
     {"type": "object", "properties": {"x": {"oneOf": [{"type": "boolean"},
                                                       {"type": "integer"}]}}}),
    ("type-list-with-two-non-null-types",
     {"type": "object", "properties": {"x": {"type": ["string", "integer"]}}}),
    ("top-level-is-an-array", {"type": "array", "items": {"type": "string"}}),
    ("top-level-has-no-properties", {"type": "object"}),
    # Both halves of the top-level test, separately. Every other case here is missing
    # `properties` as well as having the wrong `type`, so a port that dropped the type check
    # entirely still refused all of them -- measured, by a mutant that did exactly that.
    ("top-level-type-is-wrong-but-properties-is-there",
     {"type": "array", "properties": {"ok": {"type": "boolean"}}}),
    ("top-level-is-a-string-schema", {"type": "string"}),
    ("empty-properties", {"type": "object", "properties": {}}),
    ("properties-is-not-an-object", {"type": "object", "properties": []}),
    ("too-many-properties",
     {"type": "object",
      "properties": {"p%02d" % i: {"type": "boolean"} for i in range(STRUCTURED_MAX_PROPERTIES + 1)}}),
    ("too-many-options",
     {"type": "object",
      "properties": {"c": _sd_enum([str(i) for i in range(STRUCTURED_MAX_OPTIONS + 1)])}}),
    ("empty-enum", {"type": "object", "properties": {"c": _sd_enum([])}}),
    ("duplicate-choice-labels", {"type": "object", "properties": {"c": _sd_enum(["1", 1])}}),
    ("numeric-without-bounds", {"type": "object", "properties": {"n": {"type": "integer"}}}),
    ("numeric-with-float-bounds",
     {"type": "object", "properties": {"n": {"type": "number",
                                             "minimum": 0.5, "maximum": 1.5}}}),
    ("maximum-below-minimum",
     {"type": "object", "properties": {"n": {"type": "integer",
                                             "minimum": 5, "maximum": 1}}}),
    ("maximum-below-minimum-beyond-uint64",
     {"type": "object", "properties": {"huge": {"type": "integer",
                                                "minimum": 2**64 + 2, "maximum": 2**64}}}),
    ("too-many-score-levels",
     {"type": "object", "properties": {"n": {"type": "integer", "minimum": 0,
                                             "maximum": STRUCTURED_MAX_SCORE_LEVELS}}}),
    ("too-many-score-levels-huge-span",
     {"type": "object", "properties": {"huge": {"type": "integer",
                                                "minimum": -(2**70), "maximum": 2**70}}}),
    ("empty-property-schema", {"type": "object", "properties": {"c": {}}}),
    ("property-is-not-an-object", {"type": "object", "properties": {"c": "nope"}}),
    ("unresolvable-ref",
     {"type": "object", "properties": {"c": {"$ref": "#/$defs/Missing"}}, "$defs": {}}),
    ("remote-ref",
     {"type": "object", "properties": {"c": {"$ref": "https://example.test/Desk"}}}),
    ("recursive-ref",
     {"type": "object", "properties": {"c": {"$ref": "#/$defs/Node"}},
      "$defs": {"Node": {"$ref": "#/$defs/Node"}}}),
    # A non-array `anyOf`/`oneOf` is not a recognised optional wrapper, so it is left to the
    # terminal "unsupported schema" rejection: the reference guards the unwrap with
    # `isinstance(union, list)` (structured.py), which is what a port must test. Falsiness still
    # decides the fall-through to `oneOf` first -- that is `falsy-anyof-falls-through-to-oneof`
    # above -- and what survives it is only unwrapped when it is an array.
    #
    # The four shapes below are the whole surface, and each was a separate defect before #1364:
    # a truthy string and a truthy object were ITERATED, yielding no mapping branch and reaching
    # the `got 0` refusal, which blamed a union arity the request never had; a truthy number and
    # a truthy boolean are not iterable at all and leaked `TypeError: 'int' object is not
    # iterable` (`bool` subclasses `int`, so `true` leaked the same way). Keep all four pinned:
    # they are the cases a port gets wrong in different directions, and only the first two would
    # be caught by a fixture that stopped at strings and objects.
    ("truthy-non-array-anyof-is-not-a-fallthrough",
     {"type": "object", "properties": {"x": {"anyOf": "abc"}}}),
    ("truthy-non-array-anyof-with-a-oneof-to-shadow",
     {"type": "object", "properties": {"x": {"anyOf": {"a": 1},
                                             "oneOf": [{"type": "boolean"},
                                                       {"type": "null"}]}}}),
    ("truthy-non-array-anyof-number",
     {"type": "object", "properties": {"x": {"anyOf": 5}}}),
    ("truthy-non-array-oneof-boolean",
     {"type": "object", "properties": {"x": {"oneOf": True}}}),
    # The one case of the reference's top-level `isinstance(schema, dict)` check that is
    # reachable on a side where the argument is typed: a list, a string or a number cannot be
    # passed at all, and null can.
    ("top-level-is-null", None),
]


def _structured_runner(results):
    """A runner that answers from a script, so `decide` is exercised without a checkpoint.

    It accepts and records `**kwargs`, which is how the reference's `min_confidence` forwarding
    stays visible: `decide` passes it down to `predict` and `decide_batch` does not.
    """
    import copy
    import math

    class _Scripted:
        def __init__(self):
            self.predict_kwargs = []
            self.batch_kwargs = []

        def predict(self, state, questions, **kwargs):
            self.predict_kwargs.append(sorted(kwargs))
            return copy.deepcopy(results[0])

        def predict_batch(self, states, questions, **kwargs):
            self.batch_kwargs.append(sorted(kwargs))
            return [copy.deepcopy(results[i]) for i in range(len(states))]

    return _Scripted()


def _structured_result(answers):
    return {"model": "laya-rl-agent-onnx", "answers": answers,
            "usage": {"input_tokens": 12, "output_tokens": 0, "state_tokens": 9,
                      "state_tokens_dropped": 0, "truncated": False,
                      "truncated_questions": []}}


#: End-to-end `decide` / `decide_batch`: the answers a runner returns, and the decision that
#: comes back. `min_confidence` is the wiring these pin -- the gate decides which fields are
#: nulled, and the port must read the gate rather than re-implementing the rule.
STRUCTURED_CALLS = [
    ("decide-ungated", False,
     {"type": "object", "properties": {"dept": _sd_enum(["billing", "support"]),
                                       "ok": {"type": "boolean"}}}, None,
     [{"dept": _sd_answer("choice", choice="support", answer_confidence=0.9,
                          probabilities={"billing": 0.3, "support": 0.7}),
       "ok": _sd_answer("noul", noul=0.9, answer_confidence=0.55)}]),
    # One field below the bar and one above it, in the same decision: the gate is per answer,
    # so a port that nulls all or nothing passes neither half of this.
    ("decide-gated-nulls-only-the-field-below-the-bar", False,
     {"type": "object", "properties": {"dept": _sd_enum(["billing", "support"]),
                                       "ok": {"type": "boolean"}}}, 0.6,
     [{"dept": _sd_answer("choice", choice="support", answer_confidence=0.9,
                          probabilities={"billing": 0.3, "support": 0.7}),
       "ok": _sd_answer("noul", noul=0.9, answer_confidence=0.55)}]),
    ("decide-gated-nulls-everything", False,
     {"type": "object", "properties": {"dept": _sd_enum(["billing", "support"]),
                                       "ok": {"type": "boolean"}}}, 0.95,
     [{"dept": _sd_answer("choice", choice="support", answer_confidence=0.9,
                          probabilities={"billing": 0.3, "support": 0.7}),
       "ok": _sd_answer("noul", noul=0.9, answer_confidence=0.55)}]),
    # A scalar 0.0 IS a gate: states are reported and nothing is nulled.
    ("decide-gated-at-zero-nulls-nothing", False,
     {"type": "object", "properties": {"dept": _sd_enum(["billing", "support"])}}, 0.0,
     [{"dept": _sd_answer("choice", choice="billing", answer_confidence=0.1,
                          probabilities={"billing": 0.6, "support": 0.4})}]),
    # A noul reports the two-sided distribution it implies, ROUNDED to four decimals as every
    # other number in an answer is. 0.123456 is chosen so the rounding is visible: unrounded the
    # sides are 0.876544 and 0.123456, which differ from the recorded 0.8765 and 0.1235 by 4.4e-5
    # -- a gap a tolerance can see, where 0.9 would hide it at 1e-17.
    ("decide-rounds-the-nouls-two-sided-distribution", False,
     {"type": "object", "properties": {"ok": {"type": "boolean"}}}, None,
     [{"ok": _sd_answer("noul", noul=0.123456, answer_confidence=0.88)}]),
    ("decide-batch-keeps-input-order", True,
     {"type": "object", "properties": {"n": {"type": "integer", "minimum": 1, "maximum": 3}}},
     None,
     [{"n": _sd_answer("score", score=0.0, probabilities={"0": 0.8, "1": 0.1, "2": 0.1})},
      {"n": _sd_answer("score", score=1.0, probabilities={"0": 0.1, "1": 0.8, "2": 0.1})},
      {"n": _sd_answer("score", score=2.0, probabilities={"0": 0.1, "1": 0.1, "2": 0.8})}]),
    ("decide-batch-gates-each-state-on-its-own", True,
     {"type": "object", "properties": {"dept": _sd_enum(["billing", "support"]),
                                       "ok": {"type": "boolean"}}}, 0.5,
     [{"dept": _sd_answer("choice", choice="support", answer_confidence=0.9,
                          probabilities={"billing": 0.3, "support": 0.7}),
       "ok": _sd_answer("noul", noul=0.9, answer_confidence=0.55)},
      {"dept": _sd_answer("choice", choice="billing", answer_confidence=0.4,
                          probabilities={"billing": 0.6, "support": 0.4}),
       "ok": _sd_answer("noul", noul=0.2, answer_confidence=0.55)}]),
]


def structured():
    """`laya.structured`: a JSON schema as questions, and the answers projected back onto it.

    Four things a port gets wrong by default, and each has cases chosen so that getting it wrong
    changes something here:

      * a `choice` projects to the schema VALUE, not the label the model answered with. For a
        string enum the two coincide, so `enum: [10, 20, 30]` is what tells them apart.
      * a `score` is `minimum + argmax(probabilities)`. `score` itself is the probability-weighted
        LEVEL INDEX, so the fallback for an answer with no probabilities rounds it and adds
        `minimum` once -- subtracting `minimum` first and adding it back cancels out and silently
        drops it. Python's `round` is half to EVEN, which `Math.round` is not.
      * a `noul` is `>= 0.5`, so exactly 0.5 is TRUE and a port spelling it `>` differs on that
        one value and no other.
      * a low-confidence answer projects to NULL, and an UNANSWERED field is absent instead.
        "not believed" and "not asked" are different outcomes and a port that conflates them
        reports a decision nobody made.

    The pydantic half of the module is deliberately NOT recorded: there is no pydantic on the
    JVM, and `_schema_of` is the only thing between a model and the JSON-schema path this
    records.
    """
    import copy
    import math

    from laya import structured as reference
    from laya.structured import (SchemaError, answers_to_json, decide, decide_batch,
                                 plan_from_json_schema, questions_from_json_schema)

    # The mirrored limits above are only safe if they are still the reference's.
    limits = {"max_properties": reference.MAX_PROPERTIES,
              "max_options": reference.MAX_OPTIONS,
              "max_score_levels": reference.MAX_SCORE_LEVELS}
    mirrored = {"max_properties": STRUCTURED_MAX_PROPERTIES,
                "max_options": STRUCTURED_MAX_OPTIONS,
                "max_score_levels": STRUCTURED_MAX_SCORE_LEVELS}
    if limits != mirrored:
        raise AssertionError(
            "the mirrored limits %r are no longer laya.structured's %r, so every boundary case"
            " below is recorded off the boundary" % (mirrored, limits))

    schemas = []
    for cid, schema in STRUCTURED_SCHEMAS:
        plan = plan_from_json_schema(schema)
        schemas.append({
            "case": cid,
            "schema": schema,
            "questions": questions_from_json_schema(schema),
            # The plan as well as the questions: the OPTION VALUES and the score `minimum` never
            # reach a question, and they are exactly what the projection needs. A fixture that
            # recorded only the questions would leave both unpinned until a projection case
            # happened to cover them.
            "plan": [{"name": f.name, "kind": f.kind,
                      "options": [[label, value] for label, value in f.options],
                      "minimum": f.minimum} for f in plan],
        })

    def clean(value):
        if isinstance(value, float):
            if math.isnan(value):
                return "nan"
            if math.isinf(value):
                return "inf" if value > 0 else "-inf"
            return value
        if isinstance(value, dict):
            return {k: clean(v) for k, v in value.items()}
        if isinstance(value, list):
            return [clean(v) for v in value]
        return value

    projections = []
    for cid, schema, answers in STRUCTURED_PROJECTIONS:
        projections.append({"case": cid, "schema": schema, "answers": clean(answers),
                            "values": answers_to_json(answers, schema)})

    refusals = []
    for cid, schema in STRUCTURED_REFUSALS:
        try:
            questions_from_json_schema(schema)
        except SchemaError as problem:
            refusals.append({"case": cid, "schema": schema, "error": str(problem)})
        else:
            raise AssertionError("%s was supposed to be refused and was not" % cid)

    # `decide` itself: exactly one of schema/questions, and a batch over a real sequence.
    arguments = []
    for cid, call in (
            ("decide-with-both", lambda: decide(None, "s", schema={"type": "object"},
                                                questions={})),
            ("decide-with-neither", lambda: decide(None, "s")),
            ("decide-batch-with-both",
             lambda: decide_batch(None, ["s"], schema={"type": "object"}, questions={})),
            ("decide-batch-with-neither", lambda: decide_batch(None, ["s"])),
            ("decide-batch-over-a-string",
             lambda: decide_batch(None, "not a list", schema={"type": "object"})),
            ("decide-batch-without-a-batching-runner",
             lambda: decide_batch(object(), ["s"],
                                  schema={"type": "object",
                                          "properties": {"ok": {"type": "boolean"}}})),
    ):
        try:
            call()
        except (ValueError, TypeError) as problem:
            arguments.append({"case": cid, "error": str(problem)})
        else:
            raise AssertionError("%s was supposed to be refused and was not" % cid)

    calls = []
    for cid, batch, schema, threshold, scripted in STRUCTURED_CALLS:
        runner = _structured_runner([_structured_result(a) for a in scripted])
        states = ["state %d" % i for i in range(len(scripted))]
        if batch:
            decisions = decide_batch(runner, states, schema=schema, return_details=True,
                                     min_confidence=threshold)
        else:
            decisions = [decide(runner, states[0], schema=schema, return_details=True,
                                min_confidence=threshold)]
        calls.append({
            "case": cid,
            "batch": batch,
            "schema": schema,
            "min_confidence": threshold,
            # The answers the runner HANDED BACK, before the gate wrote anything into them --
            # which is what a port has to feed its own runner stub.
            "predictions": copy.deepcopy(scripted),
            "decisions": [{"values": d.values,
                           "confidence": d.confidence,
                           "answer_confidence": d.answer_confidence,
                           "probabilities": d.probabilities} for d in decisions],
            # `decide` forwards `min_confidence` to `predict`; `decide_batch` applies the gate
            # itself and forwards nothing. Recorded because a port whose runner has no such
            # keyword must take the second path for both, and this is what says so.
            "forwarded": sorted(set(sum(runner.predict_kwargs + runner.batch_kwargs, []))),
        })

    # Coverage. Each of these is a branch of the mapping, and a case list that stops reaching one
    # leaves that branch asserted by nothing -- which is how a fixture family quietly stops being
    # a gate.
    kinds = {f["kind"] for case in schemas for f in case["plan"]}
    missing_kinds = {"choice", "score", "noul"} - kinds
    if missing_kinds:
        raise AssertionError("no schema case produces a %s question"
                             % ", ".join(sorted(missing_kinds)))
    required_messages = [
        "a free string cannot be a fixed option set",
        "arrays are not supported",
        "nested objects are not supported",
        "only 'Optional[...]' unions (one non-null branch) are supported",
        "'type' has multiple non-null types",
        "expected a JSON schema object",
        "the top level must be an object with 'properties'",
        "'properties' must be a non-empty object",
        "exceeds MAX_PROPERTIES=%d" % STRUCTURED_MAX_PROPERTIES,
        "exceeds MAX_OPTIONS=%d" % STRUCTURED_MAX_OPTIONS,
        "exceeds MAX_SCORE_LEVELS=%d" % STRUCTURED_MAX_SCORE_LEVELS,
        "'enum' must not be empty",
        "duplicate choice labels",
        "needs integer 'minimum' and 'maximum'",
        "is below 'minimum'",
        "unsupported schema",
        "property must be an object",
        "is recursive",
        "does not resolve to an entry",
    ]
    recorded = [r["error"] for r in refusals]
    unreached = [m for m in required_messages if not any(m in e for e in recorded)]
    if unreached:
        raise AssertionError("no refusal case reaches: %s" % "; ".join(unreached))

    projected = [v for case in projections for v in case["values"].values()]
    omitted = sum(1 for case in projections
                  if set(case["schema"]["properties"]) - set(case["values"]))
    # A null from a FLAG and a null that is the schema's own value are different branches.
    nulled = sum(1 for case in projections for name, value in case["values"].items()
                 if value is None and case["answers"][name].get("low_confidence"))
    null_valued = sum(1 for case in projections for name, value in case["values"].items()
                      if value is None and not case["answers"][name].get("low_confidence"))
    booleans = sum(1 for v in projected if isinstance(v, bool))
    integers = sum(1 for v in projected if isinstance(v, int) and not isinstance(v, bool))
    relabelled = sum(1 for case in projections
                     for name, value in case["values"].items()
                     if isinstance(value, int) and not isinstance(value, bool)
                     and case["answers"][name]["type"] == "choice")
    no_probability_scores = sum(1 for case in projections
                                for answer in case["answers"].values()
                                if answer["type"] == "score" and not answer["probabilities"])
    shifted = sum(1 for case in projections
                  for name in case["values"]
                  if case["answers"][name]["type"] == "score"
                  and case["schema"]["properties"][name].get("minimum") not in (0, None))
    half = sum(1 for case in projections
               for answer in case["answers"].values()
               if answer.get("noul") == 0.5)
    shortfalls = [name for name, count, floor in (
        ("a null from a low-confidence answer", nulled, 3),
        ("an omitted field", omitted, 1),
        ("a schema whose own value is null", null_valued, 1),
        ("a boolean", booleans, 4),
        ("an integer level", integers, 7),
        ("a choice whose VALUE is not its label", relabelled, 2),
        ("a score with no probabilities", no_probability_scores, 3),
        ("a score whose minimum is not zero", shifted, 4),
        ("a noul of exactly 0.5", half, 1),
    ) if count < floor]
    if shortfalls:
        raise AssertionError("the projection cases no longer reach: %s" % "; ".join(shortfalls))

    gated_nulls = sum(1 for case in calls for d in case["decisions"]
                      for v in d["values"].values() if v is None)
    batched = sum(1 for case in calls if case["batch"])
    if gated_nulls < 3 or batched < 2 or len(arguments) < 4:
        raise AssertionError(
            "the end-to-end cases no longer pin the wiring: %d gated null(s), %d batch case(s),"
            " %d argument refusal(s)" % (gated_nulls, batched, len(arguments)))

    return {
        "limits": limits,
        "schemas": schemas,
        "projections": projections,
        "refusals": refusals,
        "arguments": arguments,
        "calls": calls,
    }


def _decoder_shape(tokenizer_json):
    """The decoder section's type chain, flattened, so the fixture says what it was recorded on."""
    import io
    import json

    document = json.load(io.open(tokenizer_json, encoding="utf-8"))
    node = document.get("decoder")
    if node is None:
        return None

    def shape(n):
        kind = n.get("type")
        if kind == "Sequence":
            return {"type": "Sequence",
                    "decoders": [shape(step) for step in n.get("decoders", [])]}
        return {"type": kind}

    return shape(node)


#: Results carry a usage block only, so a case's provenance is readable from one number:
#: inference returns 110+, a start hook's `ctx.skip()` returns 10+, an end hook's rewrite 510+.
def _hook_result(i):
    """One result dict in the shape `predict_batch` returns, with a usage block to aggregate."""
    return {"model": "laya-rl-agent-onnx", "answers": {},
            "usage": {"input_tokens": 10 + i, "output_tokens": i, "state_tokens": 7,
                      "state_tokens_dropped": 0, "truncated": False,
                      "truncated_questions": []}}


def _hook_questions(ids):
    """A question mapping with those ids: one noul each, which is all these cases need asked."""
    return {qid: {"noul": "is this %s" % qid} for qid in ids}


def _apply_hook_behaviour(spec, ctx, name):
    """The one behaviour a stub hook performs, named by a string the port reconstructs.

    A behaviour is data rather than a closure so the Java side can build the same chain from the
    fixture. Anything a hook is allowed to do to a call is one of these.
    """
    if spec is None or spec == "record":
        return
    verb, _, argument = spec.partition(":")
    if verb == "raise":
        raise ValueError("boom from %s" % name)
    if verb == "skip":
        ctx.skip([_hook_result(i) for i in range(int(argument))])
        return
    if verb == "states":
        ctx.states = argument.split(",") if argument else []
        return
    if verb == "questions":
        ctx.questions = _hook_questions(argument.split(",") if argument else [])
        return
    if verb == "results":
        ctx.results = [_hook_result(500 + i) for i in range(int(argument))]
        return
    if verb == "max_len":
        ctx.max_len = int(argument)
        return
    if verb == "head_max_len":
        ctx.head_max_len = int(argument)
        return
    if verb == "sleep":
        import time as _time
        _time.sleep(float(argument))
        return
    raise AssertionError("unknown hook behaviour %r" % (spec,))


def _stub_hook(log, name, events, behaviour=None, observe=False):
    """A hook implementing exactly `events`, appending to `log` and then doing `behaviour`.

    The class is called `StubHook` whatever the instance is named, because `dispatch`'s
    `raise_errors=False` warning quotes `type(hook).__name__` and that text is part of what this
    family pins -- so the port's stub has to be able to produce the same string.
    """
    def make(event):
        def method(self, ctx):
            if observe:
                log.append(_observation(name, event, ctx))
            else:
                log.append("%s.%s" % (name, event))
            spec = behaviour.get(event) if isinstance(behaviour, dict) else behaviour
            _apply_hook_behaviour(spec, ctx, name)
        method.__name__ = event
        method.__qualname__ = "StubHook.%s" % event
        return method

    namespace = {event: make(event) for event in events}
    namespace["stub_name"] = name
    return type("StubHook", (object,), namespace)()


def _observation(name, event, ctx):
    """Everything one hook can read off the context, as the fixture records it."""
    states = ctx.states
    if isinstance(states, (list, tuple)):
        states = list(states)
    questions = ctx.questions
    return {
        "call": "%s.%s" % (name, event),
        "states": states,
        "questions": list(questions) if isinstance(questions, dict) else questions,
        "model": ctx.model,
        "max_len": ctx.max_len,
        "head_max_len": ctx.head_max_len,
        # `None` is not `[]`: "inference has not run" and "inference returned nothing" are
        # different states of the call, and a start hook distinguishes them to decide whether an
        # earlier hook has already answered.
        "results": None if ctx.results is None else [r["usage"]["input_tokens"]
                                                     for r in ctx.results],
        "usage": ctx.usage,
        "error": None if ctx.error is None else str(ctx.error),
        # Popped before the fixture is written -- it is a fresh uuid4 per call, so recording
        # the value would make the file differ on every run. What IS recorded is that one call's
        # hooks all saw the SAME one, and how long it is.
        "run_id": ctx.run_id,
        "elapsed_ms_set": ctx.elapsed_ms is not None,
    }


#: (case, default hook names, installed names, per-call `hooks=` names, `on_predict_start=`
#: names, `on_predict_end=` names, whether the call runs under `_SKIP_DEFAULTS`).
HOOK_COMPOSITION_CASES = [
    ("nothing-installed", [], [], [], [], [], False),
    ("defaults-only", ["d1", "d2"], [], [], [], [], False),
    ("installed-only", [], ["i1", "i2"], [], [], [], False),
    ("per-call-only", [], [], ["p1", "p2"], [], [], False),
    # THE order contract: defaults, then installed, then per-call.
    ("defaults-then-installed-then-per-call", ["d1"], ["i1"], ["p1"], [], [], False),
    # The two convenience callables are appended AFTER the per-call hook objects, starts before
    # ends, so a `on_predict_end=` callable never runs before a `hooks=` entry's end method.
    ("callables-come-after-hook-objects", ["d1"], ["i1"], ["p1"], ["s1"], ["e1"], False),
    ("several-start-callables-keep-their-order", [], [], [], ["s1", "s2", "s3"], [], False),
    ("start-callables-before-end-callables", [], [], [], ["s1"], ["e1"], False),
    # Defaults are read at CALL time, and a scope can switch them off without unsetting them.
    ("skip-defaults-drops-only-the-defaults", ["d1", "d2"], ["i1"], ["p1"], [], [], True),
    ("skip-defaults-with-nothing-else", ["d1"], [], [], [], [], True),
]


#: (case, chain of (name, implemented events, behaviour), event dispatched, raise_errors).
HOOK_DISPATCH_CASES = [
    ("every-hook-in-order", [("a", ["on_predict_start"], None), ("b", ["on_predict_start"], None),
                             ("c", ["on_predict_start"], None)], "on_predict_start", True),
    # A hook implementing a different subset is SKIPPED for this event, not an error.
    ("a-hook-that-does-not-implement-the-event-is-skipped",
     [("a", ["on_predict_start"], None), ("b", ["on_predict_end"], None),
      ("c", ["on_predict_start"], None)], "on_predict_start", True),
    ("no-hook-implements-the-event",
     [("a", ["on_predict_end"], None)], "on_route", True),
    # Under `raise_errors` the chain STOPS at the first failure; the hooks after it never run.
    ("raising-stops-the-chain",
     [("a", ["on_predict_start"], None), ("b", ["on_predict_start"], "raise"),
      ("c", ["on_predict_start"], None)], "on_predict_start", True),
    # With it off the failure is a warning and the rest of the chain still runs, which is what a
    # telemetry hook needs: it must not be able to fail the request.
    ("raise-errors-false-warns-and-continues",
     [("a", ["on_predict_start"], None), ("b", ["on_predict_start"], "raise"),
      ("c", ["on_predict_start"], None)], "on_predict_start", False),
    ("raise-errors-false-with-every-hook-failing",
     [("a", ["on_predict_start"], "raise"), ("b", ["on_predict_start"], "raise")],
     "on_predict_start", False),
    # `ctx.skip()` does NOT short-circuit the chain. It assigns `ctx.results`, and it is
    # `predict_batch` that reads it afterwards -- so every later start hook still runs and can
    # see, and overwrite, what the earlier one answered.
    ("skip-does-not-stop-the-chain",
     [("a", ["on_predict_start"], "skip:1"), ("b", ["on_predict_start"], None)],
     "on_predict_start", True),
    ("the-other-four-events-dispatch-the-same-way",
     [("a", ["on_route", "on_load", "on_evict", "on_error"], None),
      ("b", ["on_route"], None)], "on_route", True),
    ("on-error-dispatches-over-the-same-chain",
     [("a", ["on_error"], None), ("b", ["on_error"], "raise")], "on_error", False),
    ("on-predict-end-dispatches-over-the-same-chain",
     [("a", ["on_predict_end"], None), ("b", ["on_predict_end"], None)], "on_predict_end", True),
]


#: (case, state count, result count handed to `ctx.skip`).
HOOK_SKIP_CASES = [
    ("one-result-per-state", 3, 3),
    ("one-result-for-the-whole-call", 3, 1),
    ("one-state-one-result", 1, 1),
    # Two results for one state is neither shape, and it is the shape that silently dropped rows
    # the caller was about to zip against.
    ("two-results-for-one-state", 1, 2),
    ("too-few-results", 3, 2),
    ("no-results-at-all", 3, 0),
    ("too-many-results", 2, 5),
    # An empty call: zero is both "one per state" and "none", so it is accepted.
    ("no-states-no-results", 0, 0),
    ("no-states-one-result", 0, 1),
    ("no-states-two-results", 0, 2),
]


#: (case, per-result usage blocks).
HOOK_USAGE_CASES = [
    ("one-result", [{"input_tokens": 11, "output_tokens": 0}]),
    ("several-results-sum", [{"input_tokens": 11, "output_tokens": 1},
                             {"input_tokens": 22, "output_tokens": 2},
                             {"input_tokens": 33, "output_tokens": 3}]),
    ("no-results-at-all", []),
    ("zeroes", [{"input_tokens": 0, "output_tokens": 0}]),
    # The reference coerces, because a result dict is a plain dict a hook may have rewritten.
    ("a-missing-usage-block", [{}]),
    ("a-null-usage-block", [{"__usage_is_none__": True}]),
    ("a-missing-key", [{"input_tokens": 7}]),
    ("a-null-value", [{"input_tokens": 7, "output_tokens": None}]),
    ("a-float-is-truncated", [{"input_tokens": 7.9, "output_tokens": 0}]),
]


#: Values offered to `validate_timeout`.
#:
#: The whole seconds -- 1, 2, 10, 60 -- and 1e-07 are here for the RENDERING, not the validation:
#: `_call_hook` reports an overrun with `%g`, which prints `1` where a naive port prints `1.0`
#: and `1e-07` where it prints `1.0E-7`. A whole number of seconds is the common case for a
#: deadline, so it is the common case for that line, and `laya-java` compares its own formatter
#: against the `seconds` field below rather than against a string somebody typed.
HOOK_TIMEOUT_VALUES = [None, 1, 2, 10, 60, 1.5, 0.05, 1e-07, "0.5", 0, 0.0, -1, -0.5,
                       float("nan"), float("inf"), float("-inf")]


#: (case, scripted registry operations). `enter`/`exit` bracket a `hooks_installed` block.
HOOK_REGISTRY_CASES = [
    ("add-keeps-insertion-order", ["add:a", "add:b", "add:c"]),
    ("add-a-sequence-at-once", ["add:[a,b]", "add:c"]),
    # The same instance twice is two installations, and removing by identity takes both.
    ("the-same-hook-twice", ["add:a", "add:a"]),
    ("remove-by-identity", ["add:a", "add:b", "remove:a"]),
    ("remove-takes-every-copy", ["add:a", "add:a", "add:b", "remove:a"]),
    ("remove-something-never-installed", ["add:a", "remove:b"]),
    ("a-block-installs-and-restores", ["enter:1:[t]", "exit:1"]),
    # The rule `_remove_instances` exists for: the application had already installed `a`, so the
    # block's exit must take ONE copy -- its own, the most recent -- and leave the other.
    ("a-block-over-an-already-installed-hook", ["add:a", "enter:1:[a]", "exit:1"]),
    # Two overlapping blocks. Restoring a snapshot would make the first exit remove the second
    # block's hook; taking one occurrence each does not.
    ("overlapping-blocks", ["enter:1:[x]", "enter:2:[y]", "exit:2", "exit:1"]),
    ("overlapping-blocks-exited-outermost-first",
     ["enter:1:[x]", "enter:2:[y]", "exit:1", "exit:2"]),
    # A hook added with add_hook INSIDE a block is not in any snapshot and must survive the exit.
    ("add-inside-a-block-survives-the-exit", ["enter:1:[t]", "add:d", "exit:1"]),
    ("a-block-with-several-arguments", ["enter:1:[x],[y,z]", "exit:1"]),
    ("a-block-with-nothing-in-it", ["enter:1:", "exit:1"]),
]


#: (case, default hooks, installed hooks, per-call hooks, states, question ids, hooks_raise,
#: whether the stubbed inference itself raises). Each hook is `(name, {event: behaviour})` and
#: implements EVERY event, so the log says exactly which events fired and in which order --
#: which event a hook implements is the dispatch section's subject, not this one's.
HOOK_PREDICT_CASES = [
    ("no-hooks", [], [], [], ["s0"], ["q"], True, False),
    # Question ids that are NOT in alphabetical order, deliberately: a choice's options are
    # positional and a question map is iterated, so a port that re-sorts the mapping on the way
    # into the context asks a different question than the caller wrote -- and with ids like
    # "q", "r" it would still compare clean.
    ("a-start-hook-sees-the-call", [], [], [("p", {})], ["s0", "s1"], ["urgent", "intent"],
     True, False),
    # Order end to end: a default, an installed and a per-call hook all fire, in that order, for
    # both events -- and `compose_hooks` reads the defaults at CALL time, not at construction.
    ("default-installed-and-per-call-all-fire", [("d", {})], [("i", {})], [("p", {})], ["s0"],
     ["q"], True, False),
    # A start hook rewrites the call, and it is the REWRITTEN value inference is handed.
    ("a-start-hook-rewrites-the-states", [], [], [("p", {"on_predict_start": "states:x,y,z"})],
     ["s0"], ["q"], True, False),
    # Two ids, out of alphabetical order, so a port that re-sorts the rewritten mapping on the
    # way back onto the context differs here rather than passing on a one-question rewrite.
    ("a-start-hook-rewrites-the-questions", [], [],
     [("p", {"on_predict_start": "questions:urgent,intent"})], ["s0"], ["q", "r"], True, False),
    ("a-start-hook-sets-the-token-budget", [], [], [("p", {"on_predict_start": "max_len:128"})],
     ["s0"], ["q"], True, False),
    ("a-start-hook-sets-the-head-budget", [], [],
     [("p", {"on_predict_start": "head_max_len:64"})], ["s0"], ["q"], True, False),
    # `ctx.skip()` short-circuits inference: the stub is never called and the hook's own payload
    # is what comes back.
    ("skip-answers-the-call", [], [], [("p", {"on_predict_start": "skip:1"})], ["s0"], ["q"],
     True, False),
    ("skip-one-per-state", [], [], [("p", {"on_predict_start": "skip:2"})], ["s0", "s1"], ["q"],
     True, False),
    ("skip-one-for-the-whole-call", [], [], [("p", {"on_predict_start": "skip:1"})],
     ["s0", "s1"], ["q"], True, False),
    ("skip-with-a-count-that-fits-nothing", [], [], [("p", {"on_predict_start": "skip:3"})],
     ["s0", "s1"], ["q"], True, False),
    # A later start hook can overwrite what an earlier one answered, because `ctx.skip` assigns
    # and dispatch does not stop.
    ("the-last-skip-wins", [], [], [("p", {"on_predict_start": "skip:1"}),
                                    ("p2", {"on_predict_start": "skip:2"})],
     ["s0", "s1"], ["q"], True, False),
    # An end hook may replace the whole result list, and that is the return value.
    ("an-end-hook-rewrites-the-results", [], [], [("p", {"on_predict_end": "results:1"})],
     ["s0"], ["q"], True, False),
    # A throwing hook, under each policy and at each end of the call.
    ("a-raising-start-hook-fails-the-call", [], [], [("p", {"on_predict_start": "raise"}),
                                                     ("p2", {})], ["s0"], ["q"], True, False),
    ("a-raising-start-hook-is-only-a-warning", [], [], [("p", {"on_predict_start": "raise"}),
                                                        ("p2", {})], ["s0"], ["q"], False, False),
    ("a-raising-end-hook-fails-the-call", [], [], [("p", {"on_predict_end": "raise"})], ["s0"],
     ["q"], True, False),
    ("a-raising-end-hook-is-only-a-warning", [], [], [("p", {"on_predict_end": "raise"})],
     ["s0"], ["q"], False, False),
    # Inference itself fails: on_error runs, then on_predict_end runs ANYWAY, with the error on
    # the context and `ctx.results` still None.
    ("inference-fails", [], [], [("p", {})], ["s0"], ["q"], True, True),
    # A failing on_error hook must not replace the failure that triggered it.
    ("inference-fails-with-a-raising-error-hook", [], [], [("p", {"on_error": "raise"})], ["s0"],
     ["q"], True, True),
    # A failing end hook on the FAILURE path must not mask the real error either.
    ("inference-fails-with-a-raising-end-hook", [], [], [("p", {"on_predict_end": "raise"})],
     ["s0"], ["q"], True, True),
    # The empty call: no inference, an empty result list, and the end hook still sees it.
    ("no-states", [], [], [("p", {})], [], ["q"], True, False),
]


#: The lifecycle event names, in the reference's own order, asserted against `HOOK_EVENTS` rather
#: than imported: the ORDER is what a port's enum has to agree with, and importing it would make
#: a reordering invisible here.
HOOK_EVENT_NAMES = ["on_predict_start", "on_predict_end", "on_route", "on_load", "on_evict",
                    "on_error"]


def _hook_name_of(entry):
    """The label the fixture gives one entry of a composed hook list."""
    kind = type(entry).__name__
    if kind in ("_StartAdapter", "_EndAdapter"):
        return ("start:" if kind == "_StartAdapter" else "end:") + entry.fn.laya_stub_name
    return getattr(entry, "stub_name", kind)


def _named_callable(name):
    """A plain `on_predict_start=` / `on_predict_end=` callable, labelled for the fixture."""
    def fn(ctx):
        return None
    fn.laya_stub_name = name
    return fn


def hook_dispatch():
    """`laya.hooks`: what runs, in what order, and what each hook is allowed to change.

    Hooks are the one place a caller's own code runs inside a prediction, so every observable
    here is a contract a port has to reproduce exactly. The sections below are chosen so a port
    that gets any of them wrong differs somewhere:

      * ORDER. `compose_hooks` is defaults, then installed, then per-call, and `dispatch` calls
        them in that order. A port that composes the other way round still runs every hook, so
        nothing fails -- except that the tracer a caller installed to see what the per-call hook
        did now runs first and sees nothing.
      * `ctx.skip()` assigns `ctx.results` and does NOT stop the chain. The short-circuit is
        `predict_batch` reading `ctx.results` afterwards, so a later start hook still runs and
        can overwrite the answer. A port that returns early from dispatch loses that.
      * `hooks_raise`. True fails the request at the first throwing hook and the rest of the
        chain never runs; False warns, with a message quoting the hook's class and event, and
        continues. Both ends of the call, and the failure path, are recorded.
      * what a hook SEES. The states, the questions, the model, the token-budget overrides, the
        run id shared across one call's hooks, and -- at the end -- the aggregated usage, the
        elapsed time and the error. A port that builds the context late, or rebuilds it per
        event, breaks the identity those depend on.
      * `ctx.skip()`'s count check. One result for the whole call or one per state, nothing else,
        refused INSIDE the hook under the caller's own `hooks_raise` rather than downstream --
        where it had been an `IndexError` the server mapped to a 500, and a short list
        `predict_batch` returned while the caller zipped it against their states.

    Inference is stubbed, so this family needs no checkpoint and no graph: `ONNXAgent.predict_batch`
    is driven unbound over a stub that carries only what it touches. That is also what makes the
    "skip answers the call" cases legible -- whether the model ran is recorded, not inferred.
    """
    import threading
    import warnings

    from laya.hooks import (
        HOOK_EVENTS, HookRegistry, PredictContext, _as_sequence, add_default_hook,
        aggregate_usage, clear_default_hooks, compose_hooks, default_hooks, dispatch,
        normalise_hooks, set_default_hooks, validate_timeout,
    )
    from laya.hooks import _SKIP_DEFAULTS

    assert list(HOOK_EVENTS) == HOOK_EVENT_NAMES, (
        "the lifecycle events moved: %r" % (HOOK_EVENTS,))

    # -- composition order ---------------------------------------------------
    composition = []
    for (cid, defaults, installed, per_call, starts, ends, skip_defaults) in \
            HOOK_COMPOSITION_CASES:
        log = []
        clear_default_hooks()
        set_default_hooks([_stub_hook(log, n, HOOK_EVENT_NAMES) for n in defaults])
        token = _SKIP_DEFAULTS.set(True) if skip_defaults else None
        try:
            active = compose_hooks(
                [_stub_hook(log, n, HOOK_EVENT_NAMES) for n in installed],
                [_stub_hook(log, n, HOOK_EVENT_NAMES) for n in per_call],
                [_named_callable(n) for n in starts],
                [_named_callable(n) for n in ends])
        finally:
            if token is not None:
                _SKIP_DEFAULTS.reset(token)
            clear_default_hooks()
        composition.append({
            "case": cid, "defaults": defaults, "installed": installed, "hooks": per_call,
            "on_predict_start": starts, "on_predict_end": ends,
            "skip_defaults": skip_defaults,
            "order": [_hook_name_of(entry) for entry in active],
        })

    # `default_hooks()` hands back a COPY: a caller that mutates it must not be editing the
    # process-wide list, which is the difference between a read and a handle.
    clear_default_hooks()
    probe = _stub_hook([], "probe", HOOK_EVENT_NAMES)
    set_default_hooks([probe])
    defaults_api = {"after_set": [_hook_name_of(h) for h in default_hooks()]}
    borrowed = default_hooks()
    borrowed.append(_stub_hook([], "intruder", HOOK_EVENT_NAMES))
    defaults_api["mutating_the_returned_list_changes_nothing"] = [
        _hook_name_of(h) for h in default_hooks()]
    add_default_hook(_stub_hook([], "added", HOOK_EVENT_NAMES))
    defaults_api["after_add"] = [_hook_name_of(h) for h in default_hooks()]
    clear_default_hooks()
    defaults_api["after_clear"] = [_hook_name_of(h) for h in default_hooks()]

    # -- what normalise_hooks refuses ---------------------------------------
    class _NotAHook(object):
        pass

    class _NotCallable(object):
        on_predict_start = "not a function"

    refusals = []
    for label, argument in (("a class rather than an instance", _NotAHook),
                            ("an object implementing no event", _NotAHook()),
                            ("an event attribute that is not callable", _NotCallable()),
                            ("a plain object", object())):
        try:
            normalise_hooks(argument)
            refusals.append({"input": label, "error": None})
        except TypeError as problem:
            refusals.append({"input": label, "error": str(problem)})
    for label, argument in (("a non-callable on_predict_start", 7),
                            ("a non-callable on_predict_end", "nope")):
        try:
            if "start" in label:
                normalise_hooks(None, argument, None)
            else:
                normalise_hooks(None, None, argument)
            refusals.append({"input": label, "error": None})
        except TypeError as problem:
            refusals.append({"input": label, "error": str(problem)})

    # `_as_sequence`: one hook, a list of them, or nothing, flattened the same way.
    as_sequence = [
        {"input": "none", "length": len(_as_sequence(None))},
        {"input": "one", "length": len(_as_sequence(probe))},
        {"input": "list-of-two", "length": len(_as_sequence([probe, probe]))},
        {"input": "tuple-of-three", "length": len(_as_sequence((probe, probe, probe)))},
        {"input": "empty-list", "length": len(_as_sequence([]))},
    ]

    # -- dispatch ------------------------------------------------------------
    dispatched = []
    for cid, chain, event, raise_errors in HOOK_DISPATCH_CASES:
        log = []
        hooks = [_stub_hook(log, name, events, behaviour) for name, events, behaviour in chain]
        ctx = PredictContext(states=["s0"], questions=_hook_questions(["q"]))
        raised = None
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                dispatch(hooks, event, ctx, raise_errors=raise_errors)
            except BaseException as problem:
                raised = {"type": type(problem).__name__, "message": str(problem)}
        dispatched.append({
            "case": cid, "event": event, "raise_errors": raise_errors,
            "chain": [{"name": name, "events": events, "behaviour": behaviour}
                      for name, events, behaviour in chain],
            "calls": log, "raised": raised,
            "warnings": [str(w.message) for w in caught],
            "results": None if ctx.results is None else len(ctx.results),
        })

    # -- ctx.skip() ----------------------------------------------------------
    skips = []
    for cid, n_states, n_results in HOOK_SKIP_CASES:
        ctx = PredictContext(states=["s%d" % i for i in range(n_states)],
                             questions=_hook_questions(["q"]))
        try:
            ctx.skip([_hook_result(i) for i in range(n_results)])
            skips.append({"case": cid, "states": n_states, "results": n_results,
                          "accepted": True, "error": None,
                          "assigned": [r["usage"]["input_tokens"] for r in ctx.results]})
        except ValueError as problem:
            skips.append({"case": cid, "states": n_states, "results": n_results,
                          "accepted": False, "error": str(problem),
                          "assigned": None})

    # -- aggregate_usage -----------------------------------------------------
    usages = []
    for cid, blocks in HOOK_USAGE_CASES:
        results = []
        for block in blocks:
            if block.get("__usage_is_none__"):
                results.append({"usage": None})
            elif block:
                results.append({"usage": dict(block)})
            else:
                results.append({})
        usages.append({"case": cid, "results": blocks, "total": aggregate_usage(results)})

    # -- validate_timeout ----------------------------------------------------
    timeouts = []
    for value in HOOK_TIMEOUT_VALUES:
        entry = {"input": repr(value)}
        try:
            accepted = validate_timeout(value)
            entry["accepted"] = True
            entry["value"] = accepted
            # Exactly the rendering `_call_hook` puts in its TimeoutError, which the port has to
            # reproduce character for character -- see that function and `HOOK_TIMEOUT_VALUES`.
            entry["seconds"] = None if accepted is None else "%g" % accepted
            entry["error"] = None
        except (ValueError, OverflowError) as problem:
            entry["accepted"] = False
            entry["value"] = None
            entry["seconds"] = None
            entry["error"] = str(problem)
        timeouts.append(entry)

    # -- HookRegistry --------------------------------------------------------
    registries = []
    for cid, script in HOOK_REGISTRY_CASES:
        class _Registry(HookRegistry):
            def __init__(self):
                self.hooks = ()
                self._hooks_mutex = threading.Lock()

        registry = _Registry()
        pool = {}

        def named(label):
            if label not in pool:
                pool[label] = _stub_hook([], label, HOOK_EVENT_NAMES)
            return pool[label]

        blocks = {}
        steps = []
        for op in script:
            verb, _, rest = op.partition(":")
            returned = None
            if verb == "add":
                if rest.startswith("["):
                    registry.add_hook([named(x) for x in rest[1:-1].split(",") if x])
                else:
                    registry.add_hook(named(rest))
            elif verb == "remove":
                returned = registry.remove_hook(named(rest))
            elif verb == "enter":
                block, _, arguments = rest.partition(":")
                groups = []
                for group in ([] if not arguments else arguments.split("],[")):
                    labels = [x for x in group.strip("[]").split(",") if x]
                    groups.append([named(x) for x in labels])
                manager = registry.hooks_installed(*groups)
                blocks[block] = manager
                manager.__enter__()
            elif verb == "exit":
                blocks.pop(rest).__exit__(None, None, None)
            else:
                raise AssertionError("unknown registry op %r" % (op,))
            steps.append({"op": op, "returned": returned,
                          "hooks": [_hook_name_of(h) for h in registry.hooks]})
        for leftover in list(blocks.values()):
            leftover.__exit__(None, None, None)
        registries.append({"case": cid, "script": list(script), "steps": steps,
                           "final": [_hook_name_of(h) for h in registry.hooks]})

    predicted = _hook_predict_cases()

    # The branches have to be REACHED. Every case below compares clean against a port that never
    # runs a hook at all, so a case list that stopped constructing a short-circuit, a refusal or
    # a failure would still be green -- which is the one outcome this family must not produce.
    reached = {
        "three-tier order": sum(1 for c in composition
                                if c["defaults"] and c["installed"] and c["hooks"]
                                and c["order"][:len(c["defaults"])] == c["defaults"]),
        "defaults skipped": sum(1 for c in composition if c["skip_defaults"] and c["defaults"]
                                and not set(c["defaults"]) & set(c["order"])),
        "dispatch stopped early": sum(1 for c in dispatched if c["raised"]),
        "dispatch warned and continued": sum(1 for c in dispatched
                                             if c["warnings"] and not c["raised"]),
        "dispatch skipped a hook": sum(1 for c in dispatched
                                       if len(c["calls"]) < len(c["chain"])
                                       and not c["raised"]),
        "skip refused": sum(1 for c in skips if not c["accepted"]),
        "skip accepted": sum(1 for c in skips if c["accepted"]),
        "timeout refused": sum(1 for t in timeouts if not t["accepted"]),
        "block left a hook behind": sum(1 for r in registries if r["final"]),
        "block restored": sum(1 for r in registries if not r["final"]),
        "inference short-circuited": sum(1 for c in predicted if c["inference"] is None
                                         and c["raised"] is None),
        "inference saw a rewrite": sum(1 for c in predicted if c["inference"]
                                       and (c["inference"]["states"] != c["states"]
                                            or c["inference"]["questions"] != c["questions"]
                                            or c["inference"]["overrides"])),
        "call failed": sum(1 for c in predicted if c["raised"]),
        "call warned": sum(1 for c in predicted if c["warnings"]),
        "on_error fired": sum(1 for c in predicted
                              if any(e["call"].endswith(".on_error") for e in c["calls"])),
        "a hook failure was attached, not substituted": sum(
            1 for c in predicted if c["raised"] and c["raised"]["context"]),
        "an end hook saw the aggregated usage": sum(
            1 for c in predicted
            if any(e["call"].endswith(".on_predict_end") and e["usage"] for e in c["calls"])),
    }
    thin = {name: count for name, count in reached.items() if count < 1}
    if thin or reached["skip refused"] < 4 or reached["inference short-circuited"] < 3:
        raise AssertionError(
            "the hook cases do not reach every branch this family exists to pin: %s"
            % ", ".join("%s=%d" % pair for pair in sorted(reached.items())))

    return {
        "events": HOOK_EVENT_NAMES,
        "composition": composition,
        "default_hooks_api": defaults_api,
        "normalise_refusals": refusals,
        "as_sequence": as_sequence,
        "dispatch": dispatched,
        "skip": skips,
        "usage": usages,
        "timeouts": timeouts,
        "registry": registries,
        "predict_batch": predicted,
    }


def _hook_predict_cases():
    """`ONNXAgent.predict_batch` driven over a stubbed inference, one case per contract.

    Unbound over a stub that carries only what the method touches -- the hook list, the three
    policy fields, the model id and `_infer_batch` -- so this needs no checkpoint and no graph,
    and so the fixture can record whether the model was reached at all. That last part is the
    point of the `skip` cases: "inference did not run" is the observable, and inferring it from
    the payload would not distinguish a short-circuit from a model that happened to agree.
    """
    import warnings

    from laya.hooks import clear_default_hooks, set_default_hooks

    from laya.onnx_agent import ONNXAgent

    cases = []
    for (cid, defaults, installed, per_call, states, qids, hooks_raise,
         inference_raises) in HOOK_PREDICT_CASES:
        log = []
        seen = {}

        class Stub(object):
            """Everything `predict_batch` touches on `self`, and nothing else."""

            model_id = "stub-checkpoint"
            hooks_concurrent = True
            _hooks_lock = None

            def __init__(self):
                self.hooks = [_stub_hook(log, n, HOOK_EVENT_NAMES, b, observe=True)
                              for n, b in installed]
                self.hooks_raise = hooks_raise
                self.hooks_timeout = None

            def _infer_batch(self, inner_states, inner_questions, lang=None, batch_size=None,
                             sort_by_length=False, **overrides):
                seen["states"] = list(inner_states)
                seen["questions"] = list(inner_questions)
                seen["overrides"] = dict(overrides)
                if inference_raises:
                    raise RuntimeError("the graph refused this batch")
                return [_hook_result(100 + i) for i in range(len(inner_states))]

        clear_default_hooks()
        if defaults:
            set_default_hooks([_stub_hook(log, n, HOOK_EVENT_NAMES, b, observe=True)
                               for n, b in defaults])
        questions = _hook_questions(qids)
        raised = None
        results = None
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                results = ONNXAgent.predict_batch(
                    Stub(), list(states), questions,
                    hooks=[_stub_hook(log, n, HOOK_EVENT_NAMES, b, observe=True)
                           for n, b in per_call])
        except BaseException as problem:
            raised = {"type": type(problem).__name__, "message": str(problem),
                      # The reference attaches a failing end/error hook to the real failure
                      # rather than letting it replace it, so the original is still what the
                      # caller catches and the hook's is reachable underneath.
                      "context": None if problem.__context__ is None
                                 else type(problem.__context__).__name__}
        finally:
            clear_default_hooks()

        run_ids = {entry["run_id"] for entry in log}
        for entry in log:
            del entry["run_id"]
        cases.append({
            "case": cid,
            "defaults": [{"name": n, "behaviour": b} for n, b in defaults],
            "installed": [{"name": n, "behaviour": b} for n, b in installed],
            "hooks": [{"name": n, "behaviour": b} for n, b in per_call],
            "states": list(states), "questions": qids, "hooks_raise": hooks_raise,
            "inference_raises": inference_raises,
            # What the model was handed, or null when a hook answered before it ran.
            "inference": None if "states" not in seen else {
                "states": seen["states"], "questions": seen["questions"],
                "overrides": seen["overrides"]},
            "calls": log,
            "result": None if results is None else [r["usage"]["input_tokens"] for r in results],
            "raised": raised,
            "warnings": [str(w.message) for w in caught],
            # One context per call, shared by every hook of it: that is what lets a tracer
            # correlate a start with its end without threading state of its own.
            "one_run_id_per_call": len(run_ids) <= 1,
            "run_id_hex_length": len(next(iter(run_ids))) if run_ids else None,
        })
    return cases


def digests():
    """`verify_digests` outcomes and texts: what an Agent refuses before it loads a checkpoint.

    Needs no checkpoint. Each case lays `files` out in a model directory and `graph` in a separate
    graph directory, then runs the reference with the graph's `laya.onnx` as `onnx_path`. A file
    is `[unit, times]`, its content the unit repeated. The model directory is recorded as
    `{model_dir}`.
    """
    import hashlib
    import tempfile

    from laya.revisions import verify_digests

    files = {
        "a.bin": ["weights", 1],
        "sub/b.bin": ["tokenizer", 1],
        "big.bin": ["0123456789abcdef", 200000],
        "empty.bin": ["", 0],
    }
    graph = {"laya.onnx": ["graph", 1]}

    def sha(spec):
        return hashlib.sha256((spec[0] * spec[1]).encode("utf-8")).hexdigest()

    a, b, big, empty, g = (sha(spec) for spec in (
        files["a.bin"], files["sub/b.bin"], files["big.bin"], files["empty.bin"],
        graph["laya.onnx"]))
    zero = "0" * 64

    explicit = [
        ("empty-map", {}),
        ("match", {"a.bin": a, "sub/b.bin": b, "big.bin": big, "empty.bin": empty}),
        ("match-uppercase-and-padded", {"a.bin": "\u00a0\t" + a.upper() + "\u3000\n"}),
        ("match-backslash", {"sub\\b.bin": b}),
        ("match-dot", {"./a.bin": a}),
        ("trailing-slash", {"a.bin/": a}),
        ("trailing-slashes", {"a.bin//": a}),
        ("trailing-backslash", {"sub\\b.bin\\": b}),
        ("mismatch", {"a.bin": zero}),
        ("mismatch-keeps-spelling", {"sub\\b.bin": "  ABC  "}),
        ("mismatch-blank", {"a.bin": ""}),
        ("mismatch-second", {"a.bin": a, "big.bin": zero}),
        ("first-failure-missing", {"gone.bin": zero, "a.bin": zero}),
        ("first-failure-mismatch", {"a.bin": zero, "gone.bin": zero}),
        ("missing", {"gone.bin": zero}),
        ("missing-quote", {"it's.bin": zero}),
        ("missing-both-quotes", {"it's\".bin": zero}),
        ("missing-nonprintable", {"caf\u00e9\u00a0\n\U0001f600.bin": zero}),
        ("missing-unspellable", {"a?b*c": zero}),
        ("missing-nul", {"a\u0000b": zero}),
        ("directory", {"sub": zero}),
        ("directory-dot", {".": zero}),
        ("trailing-parent", {"sub/..": zero}),
        ("absolute-posix", {"/etc/passwd": zero}),
        ("absolute-backslash", {"\\windows\\x": zero}),
        ("absolute-unc", {"\\\\host\\share\\x": zero}),
        ("absolute-drive", {"C:/x": zero}),
        ("absolute-drive-backslash", {"c:\\x": zero}),
        ("absolute-any-drive-letter", {"\U0001f600:/x": zero}),
        ("escape-empty", {"": zero}),
        ("escape-parent", {"..": zero}),
        ("escape-leading", {"../x": zero}),
        ("escape-backslash", {"..\\x": zero}),
        ("escape-middle", {"sub/../../x": zero}),
        ("escape-even-when-inside", {"sub/../a.bin": a}),
        ("drive-only", {"C:x": zero}),
        ("drive-anchored", {"a/b:c": zero}),
        ("drive-anchored-backslash", {"a\\1:c": zero}),
        ("drive-anchored-astral", {"a/\U0001f600:c": zero}),
        ("colon-third", {"ab:c": zero}),
        ("onnx", {"onnx": g}),
        ("onnx-path", {"onnx_path": g}),
        ("onnx-mismatch", {"onnx": zero}),
        ("onnx-exact-case", {"ONNX": zero}),
    ]
    environment = [
        ("unset", None, None),
        ("empty", "", None),
        ("blank", " \t\r\n\u00a0\u3000\x1c ", None),
        ("empty-object", "{}", None),
        ("match", ' \u00a0{"a.bin": "%s", "onnx": "%s"}\n' % (a.upper(), g), None),
        ("mismatch", '{"a.bin": "%s"}' % zero, None),
        ("duplicate-key-last-wins", '{"a.bin": "%s", "a.bin": "%s"}' % (zero, a), None),
        ("duplicate-key-keeps-place",
         '{"gone.bin": "1", "a.bin": "2", "gone.bin": "3"}', None),
        ("unsafe", '{"../x": "00"}', None),
        ("value-int", '{"a.bin": 7}', None),
        ("value-float", '{"a.bin": 1.50}', None),
        ("value-exponent", '{"a.bin": 1e400}', None),
        ("value-nan", '{"a.bin": NaN}', None),
        ("value-true", '{"a.bin": true}', None),
        ("value-null", '{"a.bin": null}', None),
        ("value-list", '{"a.bin": ["x", 1]}', None),
        ("value-object", '{"english": {"a.bin": "%s"}, "a.bin": {"k": null}}' % a, None),
        ("value-object-mismatch", '{"a.bin": {"k": null}}', None),
        ("not-a-mapping-list", "[]", None),
        ("not-a-mapping-string", '"a.bin"', None),
        ("not-a-mapping-number", "5", None),
        ("not-a-mapping-null", "null", None),
        ("unreadable", "{bad", None),
        ("unreadable-trailing", "{} x", None),
        ("unreadable-bom", "\ufeff{}", None),
        ("unreadable-single-quotes", "{'a.bin': '00'}", None),
        ("unreadable-too-deep", "[", 30000),
        ("explicit-empty-masks-env", "{bad", {}),
        ("explicit-wins-over-env", '{"a.bin": "%s"}' % zero, {"a.bin": a}),
    ]
    cases = [{"name": name, "expected": expected, "env": None} for name, expected in explicit]
    for name, raw, extra in environment:
        case = {"name": "env-" + name, "expected": None, "env": raw}
        if isinstance(extra, int):
            case["env_repeat"] = extra
        elif extra is not None:
            case["expected"] = extra
        cases.append(case)

    def write(root, tree):
        for name, (unit, times) in tree.items():
            path = os.path.join(root, *name.split("/"))
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "wb") as handle:
                handle.write((unit * times).encode("utf-8"))

    saved = os.environ.pop("LAYA_SHA256_DIGESTS", None)
    try:
        with tempfile.TemporaryDirectory() as root:
            model_dir = os.path.join(root, "model")
            graph_dir = os.path.join(root, "graph")
            write(model_dir, files)
            write(graph_dir, graph)
            for case in cases:
                os.environ.pop("LAYA_SHA256_DIGESTS", None)
                if case["env"] is not None:
                    os.environ["LAYA_SHA256_DIGESTS"] = case["env"] * case.get("env_repeat", 1)
                try:
                    verify_digests(model_dir, case["expected"],
                                   onnx_path=os.path.join(graph_dir, "laya.onnx"))
                except (ValueError, FileNotFoundError) as exc:
                    case["error"] = type(exc).__name__
                    case["message"] = str(exc).replace(model_dir, "{model_dir}")
                else:
                    case["error"] = None
    finally:
        os.environ.pop("LAYA_SHA256_DIGESTS", None)
        if saved is not None:
            os.environ["LAYA_SHA256_DIGESTS"] = saved
    return {"files": files, "graph": graph, "cases": cases}


def router_digests():
    """Which `expected_sha256` a `Router` builds each checkpoint with.

    Needs no checkpoint: `laya.agent` is replaced by a stub that records the keyword. Each case
    gives the environment value, the constructor's `models` and `sha256_digests`, and a list of
    steps run on the router; a `load` step records the map its build received, null for none.
    """
    import types
    from unittest import mock

    from laya.router import Router

    built = []

    class Recorder:
        def __init__(self, repo, **kwargs):
            expected = kwargs.get("expected_sha256")
            # Java holds each digest as Python reads it, `str(want)`.
            built.append(None if expected is None else {k: str(v) for k, v in expected.items()})

    stub = types.ModuleType("laya.agent")
    stub.Agent = Recorder

    a, b, c = "a" * 64, "b" * 64, "c" * 64
    flat = json.dumps({"model.safetensors": a})
    nested = json.dumps({"english": {"model.safetensors": a},
                         "multilingual": {"model.safetensors": b, "tokenizer.json": c}})
    every = [["load", "english"], ["load", "multilingual"], ["load", "typed-decisions"]]
    papers = [["register", "papers", "/p"], ["load", "papers"]]

    cases = []

    def case(name, env=None, models=None, digests=None, steps=()):
        cases.append({"name": name, "env": env, "models": models or {}, "digests": digests,
                      "steps": [{"step": list(step)} for step in steps]})

    case("unconfigured", steps=every)
    for name, env in [("unset-empty", ""), ("blank", " \t\n\u00a0\u3000 "), ("unparseable", "{not json"),
                      ("list", "[]"), ("string", '"digests"'), ("number", "7"), ("empty-object", "{}"),
                      ("flat", flat)]:
        case("env-" + name, env=env, steps=every + papers)
    case("env-nested", env=nested, models={"papers": "/p"}, steps=every + [["load", "papers"]])
    case("env-nested-padded", env="\u00a0" + nested + "\u3000", steps=every)
    case("env-nested-aliases", env=json.dumps({" EN ": {"x": a}, "ml": {"y": b}}), steps=every)
    case("env-nested-alias-collision", env=json.dumps({"en": {"x": a}, "english": {"y": b}}), steps=every)
    case("env-nested-duplicate-key", env='{"english": {"x": "1"}, "english": {"y": "2"}}', steps=every)
    case("env-nested-empty-entry", env=json.dumps({"english": {}}), steps=every)
    case("env-nested-values", env=json.dumps({"english": {"i": 5, "f": 1.5, "n": None, "t": True,
                                                          "l": ["x"], "o": {"k": "v"}}}),
         steps=[["load", "english"]])
    case("env-nested-registered-name", env=json.dumps({"Papers": {"x": a}}), models={"papers": "/p"},
         steps=[["load", "papers"]])
    case("env-mixed", env=json.dumps({"model.safetensors": a, "english": {"x": a}}))
    case("env-neither", env=json.dumps({"b": 1, "a": 2}))
    case("env-neither-list", env=json.dumps({"english": ["x"]}))
    case("env-mixed-code-point-order", env=json.dumps({"\uffff": "x", "\U0001f600": {}, "B": 1, "a": 1}))
    case("env-unknown-name", env=json.dumps({"engligh": {"x": a}}))
    case("env-unknown-before-argument", env=json.dumps({"engligh": {"x": a}}), digests={"nope": {}})
    case("argument-only", digests={"english": {"x": a}, "multilingual": None, "typed": {}}, steps=every)
    case("argument-aliases-last-wins", digests={"en": {"x": a}, "english": {"y": b}}, steps=every)
    case("argument-registered", models={"papers": "/p"}, digests={" PAPERS ": {"x": a}},
         steps=[["load", "papers"]])
    case("argument-unknown", digests={"papers": {"x": a}})
    case("argument-replaces-env-entry", env=nested, digests={"multilingual": {"z": c}}, steps=every)
    case("argument-none-masks-env-entry", env=nested, digests={"english": None}, steps=every)
    case("argument-over-flat-env", env=flat, digests={"english": {"x": b}, "multilingual": None},
         steps=every)
    case("register-nested-unnamed", env=nested, steps=papers)
    case("register-nested-later", steps=[["env", nested], ["register", "papers", "/p"], ["load", "papers"],
                                         ["load", "english"]])
    case("register-keeps-entry", models={"papers": "/p"}, digests={"papers": {"x": a}},
         steps=[["env", nested], ["register", "papers", "/q"], ["load", "papers"]])
    case("register-keeps-env-entry", env=json.dumps({"papers": {"x": a}}), models={"papers": "/p"},
         steps=[["env", ""], ["register", "papers", "/q"], ["load", "papers"]])
    case("unregister-drops-argument", models={"papers": "/p"}, digests={"papers": {"x": a}},
         steps=[["unregister", "papers"]] + papers)
    case("unregister-rereads-env", env=json.dumps({"english": {}}), models={"papers": "/p"},
         digests={"papers": {"x": a}}, steps=[["unregister", "papers"]] + papers)
    case("register-refused-mixed", models={"papers": "/p"},
         steps=[["env", '{"a": "x", "b": {}}'], ["register", "tone", "/t"], ["load", "tone"],
                ["register", "papers", "/q"], ["env", ""], ["load", "papers"]])
    case("register-unknown-env-name", steps=[["env", json.dumps({"engligh": {}})],
                                             ["register", "papers", "/p"], ["load", "papers"]])

    saved = os.environ.get("LAYA_SHA256_DIGESTS")

    def set_env(value):
        if value is None:
            os.environ.pop("LAYA_SHA256_DIGESTS", None)
        else:
            os.environ["LAYA_SHA256_DIGESTS"] = value

    def attempt(record, action):
        try:
            action()
        except ValueError as exc:
            record["message"] = str(exc)

    try:
        with mock.patch.dict(sys.modules, {"laya.agent": stub}):
            for entry in cases:
                set_env(entry["env"])
                made = {}
                attempt(entry, lambda: made.setdefault("router", Router(
                    models=entry["models"], sha256_digests=entry["digests"], max_loaded=8,
                    vega=False)))
                if "router" not in made:
                    continue
                router = made["router"]
                for record in entry["steps"]:
                    step = record["step"]
                    if step[0] == "env":
                        set_env(step[1])
                    elif step[0] == "register":
                        attempt(record, lambda: router.register(step[1], step[2]))
                    elif step[0] == "unregister":
                        router.unregister(step[1])
                    else:
                        del built[:]
                        attempt(record, lambda: router.load(step[1]))
                        if "message" not in record:
                            record["expected"] = built[0]
    finally:
        set_env(saved)
    return {"cases": cases}


def calibration_file():
    """`laya.calibrate.apply_calibration_payload` and `apply_binning_map` over the shared
    synthetic corpus in `laya-dotnet/tools/calibration_cases.py`.
    """
    import importlib.util
    import math
    import types
    import warnings
    from laya.calibrate import CALIBRATION_VERSION, apply_binning_map, apply_calibration_payload
    from laya.common import TEMP_MAX, TEMP_MIN

    cases_path = os.path.join(REPO, "laya-dotnet", "tools", "calibration_cases.py")
    spec = importlib.util.spec_from_file_location("_laya_calibration_cases", cases_path)
    calc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(calc)

    def encode_floats(value):
        if isinstance(value, float):
            if math.isnan(value):
                return "nan"
            if math.isinf(value):
                return "inf" if value > 0 else "-inf"
            return value
        if isinstance(value, list):
            return [encode_floats(v) for v in value]
        if isinstance(value, dict):
            return {k: encode_floats(v) for k, v in value.items()}
        return value

    payloads = []
    for label, text, identity_name in calc.PAYLOAD_CASES:
        identity = calc.IDENTITIES[identity_name]
        agent = types.SimpleNamespace(**identity)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                apply_calibration_payload(agent, json.loads(text))
                outcome = {
                    "result": {
                        "temperature": agent.temperature,
                        "temperature_by_options": agent.temperature_by_options,
                        "binning_map": agent.binning_map,
                    }
                }
            except Exception as exc:
                outcome = {"error_type": type(exc).__name__, "error_message": str(exc)}
        outcome["warnings"] = [
            {"category": w.category.__name__, "message": str(w.message)} for w in caught
        ]
        payloads.append(dict(label=label, json=text, identity=identity, **outcome))

    lookups = []
    for label, map_name, bucket, confidence_value in calc.LOOKUP_CASES:
        try:
            outcome = {"result": encode_floats(
                apply_binning_map(confidence_value, bucket, calc.MAPS[map_name]))}
        except Exception as exc:
            outcome = {"error_type": type(exc).__name__, "error_message": str(exc)}
        lookups.append(dict(
            label=label,
            map=map_name,
            bucket=bucket,
            confidence=encode_floats(confidence_value),
            **outcome,
        ))

    return {
        "temp_min": TEMP_MIN,
        "temp_max": TEMP_MAX,
        "version": CALIBRATION_VERSION,
        "maps": calc.MAPS,
        "payloads": payloads,
        "lookups": lookups,
    }


def option_stability():
    """OptionStabilityHook, make_variants, decide_reliability and calibrate_reliability (#1703).

    Model-free: reuses the case builders from `laya-ts/scripts/option_stability_fixtures.py`
    against this repository's `laya.hooks` and `laya.common.render_options`, plus two #1493
    cases where options already keyed A, B, ... cause a rename variant to duplicate the original.
    """
    import importlib.util
    import math
    from laya import hooks
    from laya.common import render_options

    ts_script = os.path.join(REPO, "laya-ts", "scripts", "option_stability_fixtures.py")
    spec = importlib.util.spec_from_file_location("_laya_ts_option_stability_fixtures", ts_script)
    ts_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ts_mod)

    cases = ts_mod.hook_cases(hooks, render_options)
    cases.append(ts_mod.hook_case(
        hooks, render_options, "already-lettered-sequential",
        {"A": "first", "B": "second", "C": "third"},
    ))
    cases.append(ts_mod.hook_case(
        hooks, render_options, "already-lettered-parallel-no-probe",
        {"A": "first", "B": "second"},
        layout="parallel",
        options={"variants": ["letters"]},
    ))
    # #1736: CPython 3.12's Neumaier-compensated sum() diverges from naive left-to-right addition
    # and flips the triage decision at both the accept and escalate boundaries.
    cases.append(ts_mod.hook_case(
        hooks, render_options, "compensated-sum-accept-down",
        {"yes": "allow", "no": "deny"},
        options={"variants": "fast", "accept": 0.8, "escalate": 0.6},
        supports=[0.9, 0.8, 0.7],
    ))
    cases.append(ts_mod.hook_case(
        hooks, render_options, "compensated-sum-accept-up",
        {"yes": "allow", "no": "deny"},
        options={"variants": "fast", "accept": 0.7, "escalate": 0.5},
        supports=[0.5, 0.9, 0.7],
    ))
    cases.append(ts_mod.hook_case(
        hooks, render_options, "compensated-sum-escalate-down",
        {"yes": "allow", "no": "deny"},
        options={"variants": "fast", "accept": 0.8, "escalate": 0.4},
        supports=[0.6, 0.2, 0.4],
    ))
    # Non-string states seeded via Python's repr(state) (#1738), mirroring the non-str state
    # cases in `laya-dotnet/tools/option_stability_cases.py`.
    four_opts = {"north": "North", "south": "South", "east": "East", "west": "West"}
    for name, state in [
        ("state-dict", {"a": "b"}),
        ("state-list", [1, "two", 3.0]),
        ("state-true", True),
        ("state-none", None),
        ("state-int", 7),
        ("state-nested", {
            "a": 1,
            "b": [1, 2.5, None, True, "x'y"],
            "k": {"j": [[], {}, 'q"s', "caf\u00e9", "\u6211", 1e16]},
        }),
    ]:
        cases.append(ts_mod.hook_case(
            hooks, render_options, name, four_opts, states=[state],
        ))

    decisions = [
        {"score": score, "accept": accept, "escalate": escalate,
         "expected": hooks.decide_reliability(score, accept, escalate)}
        for accept, escalate in [(None, None), (0.8, 0.6), (1.01, 0.0), (0.0, 0.0)]
        for score in [0.0, math.nextafter(0.6, 0.0), 0.6, math.nextafter(0.8, 0.0), 0.8,
                      math.nextafter(0.8, 1.0), 1.0]
    ]
    selected = [c for c in cases if c["name"] in ("below-accept", "at-accept", "above-accept")]
    scores = [c["expected_results"][0]["answers"]["q"]["reliability"]["soft_stability"]
              for c in selected]
    correct = [False, False, True]
    thresholds = list(hooks.calibrate_reliability(scores, correct, target_accuracy=1.0))

    return {
        "schema": "laya-option-stability/1",
        "variant_cases": ts_mod.variants(hooks),
        "hook_cases": cases,
        "calibration_cases": ts_mod.calibrations(hooks),
        "decision_cases": decisions,
        "pipeline": {
            "cases": [c["name"] for c in selected],
            "correct": correct,
            "options": {"targetAccuracy": 1.0},
            "thresholds": thresholds,
            "decisions": [hooks.decide_reliability(s, *thresholds) for s in scores],
        },
    }


class _ByteTokenizer(object):
    """The Java tests' `TinyCheckpoint` tokenizer: one id per UTF-8 byte, no merges."""

    mask_token = "[MASK]"
    cls_token_id, sep_token_id, mask_token_id, pad_token_id = 243, 244, 245, 246

    def __init__(self):
        reachable = [b for b in range(256) if b not in (0xC0, 0xC1) and b < 0xF5]
        self.ids = {b: i for i, b in enumerate(reachable)}

    def __call__(self, text, add_special_tokens=False, truncation=False, max_length=None):
        ids = [self.ids[b] for b in text.encode("utf-8")]
        return {"input_ids": ids[:max_length] if truncation else ids}


def token_budgets():
    """`ONNXAgent.system_one(max_len=, head_max_len=)`: the rows the graph is handed, the usage
    and the refusals, over a byte tokenizer and a session that returns zeros."""
    import numpy as np

    from laya.onnx_agent import ONNXAgent

    rows = []

    class Session(object):
        def run(self, names, feeds):
            for ids, mask, marks, live in zip(feeds["input_ids"], feeds["attention_mask"],
                                              feeds["marker_pos"], feeds["marker_mask"]):
                rows.append({"ids": [int(i) for i, m in zip(ids, mask) if m],
                             "markers": [int(p) for p, m in zip(marks, live) if m]})
            count, width = feeds["marker_pos"].shape
            return [np.zeros((count, width), dtype=np.float32),
                    np.zeros((count, 2), dtype=np.float32)]

    agent = ONNXAgent.__new__(ONNXAgent)
    agent.tok = _ByteTokenizer()
    agent.cfg = {"max_len": 160, "head_max_len": 96}
    agent.session = Session()
    agent.temperature = [1.0, 1.0, 1.0]
    agent.temperature_by_options = {}
    agent.lang_temperatures = {}
    agent.hooks = []
    agent._hooks_mutex = threading.Lock()

    questions = {
        "route": {"type": "choice", "instructions": "Which team should take this?",
                  "criteria": {"billing": "refunds and invoices", "support": "login problems"}},
        "urgent": {"type": "noul", "instructions": "Is this urgent?"},
    }
    states = {
        "text": " ".join("word%02d" % i for i in range(40)),
        "turns": [{"role": "user", "content": "turn %02d of the conversation" % i}
                  for i in range(8)],
    }
    budgets = [(None, None), (96, None), (512, None), (None, 40), (96, 24), (None, 16),
               (None, 1), (None, 0), (None, -5), (60, None), (30, None), (1, None), (0, None),
               (-3, None)]
    cases = []
    for name, state in states.items():
        for max_len, head_max_len in budgets:
            del rows[:]
            case = {"state": name, "max_len": max_len, "head_max_len": head_max_len}
            try:
                result = agent.system_one(state, questions, max_len=max_len,
                                          head_max_len=head_max_len)
                case["rows"] = list(rows)
                case["usage"] = result["usage"]
            except ValueError as exc:
                case["error"] = str(exc)
            cases.append(case)
    return {"config": agent.cfg, "questions": questions, "states": states, "cases": cases}


_OWN_ROUTING = {"model": "own"}


def routed_results():
    """Which `routing` block a `Router` result carries, and what `Router.decide` forwards."""
    from laya.router import Router

    received = []

    class Agent(object):
        """Returns its own `routing` when told to."""

        own = False

        def _result(self, questions):
            result = {"model": "stub", "answers": {q: {"type": "noul", "noul": 0.75,
                                                       "confidence": 0.5,
                                                       "answer_confidence": 0.75}
                                                   for q in questions},
                      "usage": {"input_tokens": 1, "output_tokens": 0}}
            if self.own:
                result["routing"] = dict(_OWN_ROUTING)
            return result

        def system_one(self, state, questions, lang=None, **kwargs):
            received.append(dict(kwargs, call="system_one", lang=lang))
            return self._result(questions)

        def predict_long(self, state, questions, **kwargs):
            return self._result(questions)

        def predict_batch(self, states, questions, batch_size=None, lang=None, **kwargs):
            received.append(dict(kwargs, call="predict_batch", lang=lang, states=len(states)))
            return [self._result(questions) for _ in states]

    agent = Agent()
    router = Router()
    router.attach("english", agent)
    questions = {"urgent": {"type": "noul", "instructions": "Is this urgent?"}}

    def kept(result):
        routing = result["routing"]
        if routing == _OWN_ROUTING:
            return "own"
        return {key: routing[key] for key in ("model", "repo", "reason")}

    def skip(own):
        def hook(ctx):
            result = agent._result(ctx.questions)
            result.pop("routing", None)
            if own:
                result["routing"] = dict(_OWN_ROUTING)
            ctx.skip([result])
        return hook

    scenarios = {}
    for own in (False, True):
        suffix = "-own" if own else ""
        agent.own = own
        seen = []
        scenarios["predict" + suffix] = kept(router.predict(
            "hello", questions, model="english",
            on_predict_end=lambda ctx: seen.append(kept(ctx.results[0]))))
        scenarios["predict-end-hook" + suffix] = seen[0]
        scenarios["long" + suffix] = kept(router.predict_long("hello", questions, model="english"))
        scenarios["batch" + suffix] = kept(router.predict_batch(
            [{"state": "hello", "questions": questions, "model": "english"}])[0])
        agent.own = False
        scenarios["skip" + suffix] = kept(router.predict(
            "hello", questions, model="english", on_predict_start=skip(own)))
        scenarios["long-skip" + suffix] = kept(router.predict_long(
            "hello", questions, model="english", on_predict_start=skip(own)))
        scenarios["batch-skip" + suffix] = kept(router.predict_batch(
            [{"state": "hello", "questions": questions, "model": "english"}],
            on_predict_start=skip(own))[0])

    schema = {"type": "object", "properties": {"urgent": {"type": "boolean"}}}
    del received[:]
    details = router.decide("hello", schema, model="english", max_len=300, head_max_len=100,
                            return_details=True)
    decide = {"received": list(received), "routing": kept({"routing": details.routing}),
              "values": details.values}
    del received[:]
    batch = router.decide_batch(["one", "two"], schema, model="english", max_len=300,
                                head_max_len=100, return_details=True)
    decide_batch = {"received": list(received),
                    "routing": [kept({"routing": item.routing}) for item in batch],
                    "values": [item.values for item in batch]}
    return {"scenarios": scenarios, "decide": decide, "decide_batch": decide_batch}


def metrics():
    """`ece_score`, `confidence_from_probs` and `QTYPES`."""
    import numpy as np

    from laya.common import QTYPES, confidence_from_probs, ece_score

    rng = np.random.RandomState(7)

    def number(value):
        return "nan" if value != value else value

    ece = []

    def record(conf, correct, bins):
        case = {"confidence": [number(float(v)) for v in conf],
                "correct": [float(v) for v in correct], "bins": bins}
        try:
            case["value"] = number(ece_score(np.array(conf, dtype=float),
                                             np.array(correct, dtype=float), bins))
        except (ValueError, IndexError) as exc:
            case["error"] = str(exc)
        ece.append(case)

    for size in (0, 1, 5, 9, 17, 130, 300):
        conf = rng.random_sample(size)
        correct = (rng.random_sample(size) < conf).astype(float)
        for bins in (1, 3, 15):
            record(conf.tolist(), correct.tolist(), bins)
    edges = [0.0, 1.0, 1.0 / 3.0, 2.0 / 3.0, 0.2, 0.4, 0.6, 1.0 / 15.0, -0.5, 1.5, float("nan")]
    for bins in (3, 5, 10, 15):
        record(edges, [1.0, 0.0] * 5 + [1.0], bins)
    record([0.5, 0.6], [1.0], 0)
    record([0.5, 0.6], [1.0], -1)
    record([0.5, 0.6, 0.7], [1.0, 0.0], 15)
    record([], [1.0], 15)

    probs = []
    inputs = [([], 0), ([0.3], 1), ([0.9, 0.9], 1), ([0.5, 0.5], 2), ([1.0, 0.0], 2),
              ([0.7, 0.2, 0.1], 3), ([0.7, 0.2, 0.1], 2), ([0.7, 0.2], 4), ([2.0, -1.0], 2),
              ([0.0, 0.0], 2)]
    for size in (7, 11, 40, 200):
        p = rng.random_sample(size)
        inputs.append(((p / p.sum()).tolist(), size))
    for p, k in inputs:
        probs.append({"p": p, "k": k,
                      "value": confidence_from_probs(np.array(p, dtype=float), k)})
    return {"qtypes": QTYPES, "ece": ece, "confidence_from_probs": probs}


FAMILIES = {
    "calibration_file.json": calibration_file,
    "digests.json": digests,
    "router_digests.json": router_digests,
    "structured.json": structured,
    "confidence_gate.json": confidence_gate,
    "jev_confidence.json": jev_confidence,
    "predict_long.json": predict_long_scan,
    "window_plan.json": window_plan,
    "lang_tables.json": lang_tables,
    "lang_detect.json": lang_detect,
    "presets.json": presets,
    "router.json": router,
    "route_batch.json": route_batch,
    "shortlist.json": shortlist,
    "tournament.json": tournament,
    "tournament_golden.json": tournament_golden,
    "tokenizer_ids.json": tokenizer_ids,
    "decode_text.json": decode_text,
    "sequences.json": sequences,
    "decode.json": decode_answers,
    "option_order.json": option_order,
    "lang_temperatures.json": lang_temperatures,
    "load_checks.json": load_checks,
    "python_json.json": python_json,
    "json_numbers.json": json_numbers,
    "email.json": email_clean,
    "predict.json": predict_golden,
    "typed_decisions.json": typed_decisions_golden,
    "hooks.json": hook_dispatch,
    "option_stability.json": option_stability,
    "token_budgets.json": token_budgets,
    "routed_results.json": routed_results,
    "metrics.json": metrics,
}


def render(payload):
    """One canonical serialisation, so `--check` compares content and never formatting.

    `sort_keys` is deliberately OFF. Key order is not formatting here, it is data: a `choice`
    question's options are rendered in the criteria map's INSERTION order, so sorting the keys on
    the way into the fixture asks a different question than the one that was measured, and a state
    dict re-serialised in sorted order tokenizes differently. Sorting them made the committed
    fixture disagree with the library it was generated from, and a port that matched the fixture
    was wrong in exactly the way the fixture existed to prevent. Python dicts preserve insertion
    order and this generator builds them deterministically, so the output is still canonical.
    """
    return json.dumps(payload, indent=2, ensure_ascii=False) + "\n"


def unverifiable(payload):
    """True when regeneration produced nothing but skip markers.

    A family that needs a checkpoint or an exported graph records `{"skipped": ...}` when it cannot
    reach one. That must never be mistaken for data:

    * in write mode it would REPLACE a good committed fixture with a skip marker, so running this
      script on a machine without the checkpoints would silently delete the parity expectations;
    * in `--check` mode it would be reported as drift against the committed file, so the gate would
      fail for the one reason that is not a problem.

    Both are refused below. `--strict` turns "could not verify" into an error, which is what a CI
    lane that DID download the checkpoints should pass -- there, a skip means the download failed.
    """
    if not isinstance(payload, dict):
        return False
    if "skipped" in payload:
        return True
    # ANY section, not all of them. `tokenizer_ids.json` carries a `corpus_text` section that is
    # always present, so requiring every section to be skipped let a payload through whose two
    # per-checkpoint halves were both skip markers -- and the write replaced a 107 KB fixture with
    # a 9 KB one. Partial regeneration is still unsafe to write.
    #
    # At ANY depth, not just one level down. This looked only at the payload's immediate values,
    # and `decode_text.json` groups its per-checkpoint sections under a `by` key -- so the skip
    # markers sat two levels down, the payload was judged regenerable, and both halves of this
    # docstring came true at once: on a machine without the checkpoints, `--check` reported the
    # committed fixture as stale, and a plain run replaced 75 KB of parity expectations with 7 KB
    # of skip markers. Measured, not reasoned about. A family should not have to keep its sections
    # at the top level to be seen, so the search descends instead.
    return _mentions_skip(payload)


def _mentions_skip(node):
    """True when a skip MARKER appears anywhere in the payload.

    A marker is a dict of exactly one `skipped` key, which is what every builder above writes.
    Merely containing a `skipped` key is not enough, and that is not a hypothetical distinction:
    `decode_text.json` records, per text, what the reference returns with special tokens skipped
    and without, and the first version of that family named the first of those two fields
    `skipped`. The recursion below read it as a marker, so a fully recorded family reported itself
    unregenerable -- with the checkpoints present it was left alone instead of checked, and
    `--strict` in the parity lane would have failed on a family that had just been recorded
    correctly.

    That field is now `skipping_specials`, so the collision no longer exists in this script and
    nothing here depends on the exact-key rule to avoid it. The rule stays because it is the
    correct test for a marker, and because the next family to record a `skipped` field should not
    have to discover this interaction the way that one did.
    """
    if isinstance(node, dict):
        if set(node) == {"skipped"}:
            return True
        return any(_mentions_skip(value) for value in node.values())
    if isinstance(node, list):
        return any(_mentions_skip(item) for item in node)
    return False


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true",
                        help="do not write; exit 1 if a committed fixture would change")
    parser.add_argument("--only", action="append", metavar="FILE",
                        help="restrict to one fixture file (repeatable)")
    parser.add_argument("--out", metavar="DIR",
                        help="read and write fixtures in DIR instead of laya-java/fixtures, so a "
                             "port that keeps its own copy can regenerate without touching this one")
    parser.add_argument("--strict", action="store_true",
                        help="treat a family that cannot be regenerated as an error, for a lane "
                             "that is supposed to have the checkpoints")
    args = parser.parse_args(argv)

    # A --only naming no family used to exit 0 and print "fixtures match laya", so one typo --
    # a hyphen for an underscore, a renamed file, a family dropped from FAMILIES -- turned the
    # whole gate into a no-op that actively asserted the opposite.
    if args.only:
        unknown = sorted(set(args.only) - set(FAMILIES))
        if unknown:
            print("gen_fixtures: no such fixture family: %s\n  known families: %s"
                  % (", ".join(unknown), ", ".join(sorted(FAMILIES))), file=sys.stderr)
            return 2

    target_dir = os.path.abspath(args.out) if args.out else FIXTURES
    if not args.check:
        os.makedirs(target_dir, exist_ok=True)
    stale, written, unverified = [], [], []
    examined = 0
    for filename, build in sorted(FAMILIES.items()):
        if args.only and filename not in args.only:
            continue
        examined += 1
        path = os.path.join(target_dir, filename)
        payload = build()
        fresh = render(payload)
        # A fresh --out directory holds nothing to protect, so "left alone" there would leave the
        # file absent and look like success; under --strict it is the error it is everywhere else.
        if unverifiable(payload) and (os.path.exists(path) or (args.out and args.strict)):
            unverified.append(filename)
            continue
        if args.check:
            try:
                with open(path, "r", encoding="utf-8") as handle:
                    current = handle.read()
            except OSError:
                stale.append("%s is missing" % filename)
                continue
            if current != fresh:
                stale.append("%s is stale" % filename)
        else:
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(fresh)
            written.append("%s (%d bytes)" % (filename, len(fresh)))

    for filename in unverified:
        print("gen_fixtures: %s left alone: it needs a checkpoint or an exported graph this run "
              "could not reach" % filename, file=sys.stderr)
    if unverified and args.strict:
        print("gen_fixtures: --strict was asked for, so a family this run could not regenerate is "
              "an error: the checkpoints were expected to be present", file=sys.stderr)
        return 1

    if args.check:
        for line in stale:
            print("gen_fixtures: " + line, file=sys.stderr)
        if stale:
            print("gen_fixtures: run laya-java/scripts/gen_fixtures.py and commit the result",
                  file=sys.stderr)
            return 1
        if examined == 0:
            # Belt and braces with the --only validation above: reporting a match after
            # comparing nothing is the one outcome this gate must never produce.
            print("gen_fixtures: no fixture family was examined, so nothing was checked",
                  file=sys.stderr)
            return 2
        print("gen_fixtures: %d family/families match laya%s"
              % (examined,
                 " (%d unverified)" % len(unverified) if unverified else ""))
        return 0
    for line in written:
        print("wrote " + line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
