import unicodedata

from src.data.tokenize import glued_split_points, tokenize


def texts(tokens):
    return [t.text for t in tokens]


def test_offsets_point_into_raw_text():
    text = "Pin trâu,  camera đẹp!"
    for tok in tokenize(text):
        assert text[tok.start:tok.end] == tok.text


def test_punctuation_and_emoji_are_single_tokens():
    assert texts(tokenize("đẹp,cầm chắc tay😑!!")) == ["đẹp", ",", "cầm", "chắc", "tay", "😑", "!", "!"]


def test_multi_codepoint_emoji_stay_whole():
    assert texts(tokenize("ok 👍🏽 ❤️ 👨‍👩‍👧")) == ["ok", "👍🏽", "❤️", "👨‍👩‍👧"]


def test_combining_marks_stay_in_their_syllable():
    nfd = unicodedata.normalize("NFD", "Điện thoại tốt")
    assert [unicodedata.normalize("NFC", t) for t in texts(tokenize(nfd))] == ["Điện", "thoại", "tốt"]


def test_glued_words_are_split():
    assert texts(tokenize("máy quá OKPin trâu")) == ["máy", "quá", "OK", "Pin", "trâu"]
    assert texts(tokenize("đẹpPin tốtNhân viên")) == ["đẹp", "Pin", "tốt", "Nhân", "viên"]
    assert texts(tokenize("SAMSUNGGalaxy")) == ["SAMSUNG", "Galaxy"]


def test_camel_case_words_and_typos_are_not_split():
    for word in ["iPhone", "4000mAh", "WiFi", "YouTube", "iOS", "tôI", "đIện", "TGDĐ", "ssA50"]:
        assert texts(tokenize(word)) == [word], word


def test_glued_split_can_be_turned_off():
    assert texts(tokenize("đẹpPin", split_glued=False)) == ["đẹpPin"]
    assert glued_split_points("đẹpPin") == [3]


def test_forced_cuts_split_inside_words():
    assert texts(tokenize("Nhận định chung", cut_points=[1])) == ["N", "hận", "định", "chung"]
    assert texts(tokenize("ngon giá rẻĐc", cut_points=[11])) == ["ngon", "giá", "rẻ", "Đc"]


def test_cut_points_on_token_edges_change_nothing():
    text = "pin trâu"
    assert tokenize(text, cut_points=[0, 3, 4, 8]) == tokenize(text)
