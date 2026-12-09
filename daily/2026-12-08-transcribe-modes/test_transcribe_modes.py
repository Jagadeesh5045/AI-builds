import sys; sys.path.insert(0, ".")
from transcribe_modes import *

W = lambda t, s, e, c=1.0: Word(t, s, e, c)
RAW = [W("Um",0,.2,.9), W("we",.25,.4), W("we",.41,.55), W("need",.6,.85),
       W("the",.9,1.02), W("report",1.05,1.4), W("uh",1.45,1.6,.8),
       W("by",1.65,1.8), W("Friday",1.85,2.2), W("like",2.25,2.45,.3), W("today",2.5,2.8)]

def test_clean_removes_fillers_and_stutter():
    assert render(clean_transcript(RAW)) == "we need the report by Friday today"
def test_clean_preserves_timestamps():
    c = clean_transcript(RAW)
    assert c[0].start == 0.25 and c[-1].end == 2.8
    assert all(b.start >= a.end for a, b in zip(c, c[1:]))
def test_confident_like_is_kept():
    ws = [W("I",0,.2), W("like",.25,.5,.95), W("tea",.55,.8)]
    assert render(clean_transcript(ws)) == "I like tea"
def test_gaps_show_removed_filler_silence():
    assert max(gaps(clean_transcript(RAW))) >= 0.3
def test_detect_english():
    assert detect_language("the report is ready and we send it today")[0] == "en"
def test_detect_spanish():
    assert detect_language("el informe es bueno y de la casa")[0] == "es"
def test_detect_german():
    assert detect_language("der Bericht ist gut und das ist klar")[0] == "de"
def test_detect_unknown():
    assert detect_language("xyzzy plugh")[0] == "unknown"
def test_wer_clean_beats_verbatim():
    ref = "we need the report by Friday today"
    assert wer(ref, render(clean_transcript(RAW)))[0] == 0.0
    assert wer(ref, render(RAW))[0] > 0.3
def test_wer_counts():
    assert wer("a b c", "a x c") == (round(1/3,4), (1,0,0))
    assert wer("a b c", "a c") == (round(1/3,4), (0,1,0))
def test_routing():
    assert route_model(20, .3, False)[0] == "nano"
    assert route_model(600, .3, True)[0] == "full"
    assert route_model(600, .3, True, edge_only=True)[0] == "nano"
    assert route_model(600, .05, False)[0] == "full"
def test_word_rejects_negative_duration():
    try:
        W("x", 1.0, 0.5); assert False
    except ValueError: pass
