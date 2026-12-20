"""
Smoke tests for Slovenian lemmatisation regressions.

Cases come from Trendi corpus analysis, where newer classla releases started
producing wrong lemmas that older ones got right:
  * drugouvrščen / petouvrščen / novozaposlen  ->  "...eeen" style lemmas
    (e.g. "novozaposleen"), seen when the word is tagged Agp instead of App
  * UI  ->  "Ui" when tagged as a proper noun (Np)

Known regressions are marked xfail(strict=True): CI stays green while they are
broken, and fails as soon as one is fixed so the marker can be removed.

Models are taken from CLASSLA_RESOURCES_DIR (default ~/classla_resources) and
downloaded there on first run.
"""

import os

import pytest

import classla
from classla.resources.common import DEFAULT_MODEL_DIR

KNOWN_REGRESSION = pytest.mark.xfail(strict=True, reason="lemmatisation regression reported from Trendi corpus")

# (sentence, token, expected lemma). Each case is lemmatised in its own sentence,
# because the tag (and therefore the lemma) depends on context.
CASES = [
    pytest.param("Drugouvrščen tekmovalec je čestital zmagovalcu.", "Drugouvrščen", "drugouvrščen", id="drugouvrscen"),
    pytest.param("Drugouvrščeni Slovenec je bil zadovoljen.", "Drugouvrščeni", "drugouvrščen", id="drugouvrsceni"),
    pytest.param("Drugouvrščena ekipa je bila zadovoljna.", "Drugouvrščena", "drugouvrščen", id="drugouvrscena"),
    pytest.param("Zmagovalec je čestital petouvrščenemu.", "petouvrščenemu", "petouvrščen", id="petouvrscenemu"),
    pytest.param("Dobil je petouvrščen projekt.", "petouvrščen", "petouvrščen", id="petouvrscen"),
    pytest.param("Petouvrščeni tekmovalci so jezni.", "Petouvrščeni", "petouvrščen", id="petouvrsceni",
                 marks=KNOWN_REGRESSION),
    pytest.param("Novozaposlen delavec je dobil projekt.", "Novozaposlen", "novozaposlen", id="novozaposlen"),
    pytest.param("Novozaposleni delavci so prišli.", "Novozaposleni", "novozaposlen", id="novozaposleni",
                 marks=KNOWN_REGRESSION),
    pytest.param("Prišla je novozaposlena učiteljica.", "novozaposlena", "novozaposlen", id="novozaposlena",
                 marks=KNOWN_REGRESSION),
    pytest.param("Število novozaposlenih raste.", "novozaposlenih", "novozaposlen", id="novozaposlenih",
                 marks=KNOWN_REGRESSION),
    pytest.param("UI je prihodnost.", "UI", "UI", id="UI-common-noun"),
    pytest.param("Zato se o UI veliko govori.", "UI", "UI", id="UI-mid-sentence"),
    pytest.param("UI bo spremenila delo.", "UI", "UI", id="UI-proper-noun",
                 marks=KNOWN_REGRESSION),
]


@pytest.fixture(scope="module")
def nlp():
    if not os.path.isdir(os.path.join(DEFAULT_MODEL_DIR, "sl")):
        classla.download(lang="sl", dir=DEFAULT_MODEL_DIR, logging_level="WARNING")
    return classla.Pipeline(lang="sl", dir=DEFAULT_MODEL_DIR, processors="tokenize,pos,lemma",
                            use_gpu=False, logging_level="WARNING")


@pytest.mark.parametrize("sentence, token, expected", CASES)
def test_lemma(nlp, sentence, token, expected):
    words = [w for s in nlp(sentence).sentences for w in s.words]
    matches = [w for w in words if w.text == token]
    assert matches, f"token {token!r} not found in {[w.text for w in words]}"
    word = matches[0]
    assert word.lemma == expected, f"{token!r} (xpos={word.xpos}) lemmatised as {word.lemma!r}, expected {expected!r}"
