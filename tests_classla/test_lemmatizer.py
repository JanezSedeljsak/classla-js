"""
Basic testing of lemmatization
"""

import pytest

import classla
import classla.models.lemmatizer as trainer

from tests_classla import *

with open('test_data/slovenian.raw') as f:
    SL_DOC = f.read()

with open('test_data/slovenian.lemmatizer') as f:
    SL_DOC_LEMMATIZER_MODEL_GOLD = f.read()


SL_DOC_SMALL = "France Prešeren se je rodil v vrbi."

SL_DOC_IDENTITY_GOLD = """
<Token id=1;words=[<Word id=1;text=France;lemma=France>]>
<Token id=2;words=[<Word id=2;text=Prešeren;lemma=Prešeren>]>
<Token id=3;words=[<Word id=3;text=se;lemma=se>]>
<Token id=4;words=[<Word id=4;text=je;lemma=je>]>
<Token id=5;words=[<Word id=5;text=rodil;lemma=rodil>]>
<Token id=6;words=[<Word id=6;text=v;lemma=v>]>
<Token id=7;words=[<Word id=7;text=vrbi;lemma=vrbi>]>
<Token id=8;words=[<Word id=8;text=.;lemma=.>]>
""".strip()


def test_identity_lemmatizer():
    nlp = classla.Pipeline(**{'processors': 'tokenize,lemma', 'dir': TEST_MODELS_DIR, 'lang': 'sl',
                                  'lemma_use_identity': True})
    doc = nlp(SL_DOC_SMALL)
    assert SL_DOC_IDENTITY_GOLD == '\n\n'.join([sent.tokens_string() for sent in doc.sentences])


def test_full_lemmatizer():
    nlp = classla.Pipeline(**{'processors': 'tokenize,pos,lemma', 'dir': TEST_MODELS_DIR, 'lang': 'sl'})
    doc = nlp(SL_DOC)
    assert SL_DOC_LEMMATIZER_MODEL_GOLD == '\n\n'.join([sent.tokens_string() for sent in doc.sentences])


# Regressions reported from the Trendi corpus: newer releases produce "-een" lemmas
# (e.g. "novozaposleen") for words tagged Agp, and "Ui" for UI tagged as a proper noun.
# Each case is lemmatised in its own sentence, because the tag depends on context.
SL_LEMMA_REGRESSION_CASES = [
    pytest.param("Drugouvrščen tekmovalec je čestital zmagovalcu.", "Drugouvrščen", "drugouvrščen", id="drugouvrscen"),
    pytest.param("Drugouvrščeni Slovenec je bil zadovoljen.", "Drugouvrščeni", "drugouvrščen", id="drugouvrsceni"),
    pytest.param("Drugouvrščena ekipa je bila zadovoljna.", "Drugouvrščena", "drugouvrščen", id="drugouvrscena"),
    pytest.param("Zmagovalec je čestital petouvrščenemu.", "petouvrščenemu", "petouvrščen", id="petouvrscenemu"),
    pytest.param("Dobil je petouvrščen projekt.", "petouvrščen", "petouvrščen", id="petouvrscen"),
    pytest.param("Petouvrščeni tekmovalci so jezni.", "Petouvrščeni", "petouvrščen", id="petouvrsceni"),
    pytest.param("Novozaposlen delavec je dobil projekt.", "Novozaposlen", "novozaposlen", id="novozaposlen"),
    pytest.param("Novozaposleni delavci so prišli.", "Novozaposleni", "novozaposlen", id="novozaposleni"),
    pytest.param("Prišla je novozaposlena učiteljica.", "novozaposlena", "novozaposlen", id="novozaposlena"),
    pytest.param("Število novozaposlenih raste.", "novozaposlenih", "novozaposlen", id="novozaposlenih"),
    pytest.param("UI je prihodnost.", "UI", "UI", id="UI-common-noun"),
    pytest.param("Zato se o UI veliko govori.", "UI", "UI", id="UI-mid-sentence"),
    pytest.param("UI bo spremenila delo.", "UI", "UI", id="UI-proper-noun"),
]


@pytest.fixture(scope="module")
def sl_lemma_pipeline():
    return classla.Pipeline(**{'processors': 'tokenize,pos,lemma', 'dir': TEST_MODELS_DIR, 'lang': 'sl'})


@pytest.mark.parametrize("sentence, token, expected", SL_LEMMA_REGRESSION_CASES)
def test_lemma_regressions(sl_lemma_pipeline, sentence, token, expected):
    words = [w for s in sl_lemma_pipeline(sentence).sentences for w in s.words]
    matches = [w for w in words if w.text == token]
    assert matches, f"token {token!r} not found in {[w.text for w in words]}"
    word = matches[0]
    assert word.lemma == expected, f"{token!r} (xpos={word.xpos}) lemmatised as {word.lemma!r}, expected {expected!r}"


def test_lemmatizer_sloleks_trainer():
    trainer.main(args=['--model_dir', 'test_data/train/data', '--model_file', 'ssj500k+Sloleks.pt', '--train_file', 'test_data/train/tagger_lemmatizer_parser_example.conll',
                       '--eval_file', 'test_data/train/tagger_lemmatizer_parser_example.conll', '--output_file', 'test_data/train/data/lemmatizer', '--gold_file', 'test_data/train/tagger_lemmatizer_parser_example.conll',
                       '--mode', 'train', '--num_epoch', '1', '--decay_epoch', '20',  '--pos', '--pos_model_path', 'classla_test/models/sl/pos/standard.pt'])

def test_lemmatizer_trainer():
    trainer.main(args=['--model_dir', 'test_data/train/data', '--model_file', 'ssj500k+Sloleks.pt', '--train_file', 'test_data/train/tagger_lemmatizer_parser_example.conll',
                       '--eval_file', 'test_data/train/tagger_lemmatizer_parser_example.conll', '--output_file', 'test_data/train/data/lemmatizer', '--gold_file', 'test_data/train/tagger_lemmatizer_parser_example.conll',
                       '--mode', 'train', '--num_epoch', '1', '--decay_epoch', '20',  '--pos', '--external_dict', 'test_data/train/external_dict_example.tsv'])

def test_lemmatizer_evaluation():
    trainer.main(args=['--model_dir', 'test_data/train/data', '--model_file', 'ssj500k+Sloleks.pt',
                       '--eval_file', 'test_data/train/tagger_lemmatizer_parser_example.conll', '--output_file', 'test_data/train/data/lemmatizer', '--gold_file', 'test_data/train/tagger_lemmatizer_parser_example.conll',
                       '--mode', 'predict', '--pos_model_path', TEST_MODELS_DIR + '/sl/pos/standard.pt', '--pos_force_inf_lexicon'])
