"""Tests for the pure text-heuristic functions in app/main.py — the
deterministic pre-agent dispatch chain that decides whether a message is
an address, an email, a bare product selection, an affirmative/decline,
etc., BEFORE anything reaches the LLM. This is some of the most
bug-history-laden code in the project: every function here has a real,
previously-shipped failure mode documented in its own comment ("order
col-001" mistaken for an address, "hyderabad" as a bare place-name
address, "last one" fabricating an unrelated product list, "yes please"
and "ok continue bro" falling through to a stuck loop, "no new one" not
being recognized as rejecting the address on file) — none of which had a
pinned regression test until now, only ever verified by hand via curl.

No LLM or database needed — every function tested here is pure text
matching.
"""

import pytest

from app import main


class TestExtractEmail:
    def test_extracts_email_and_removes_it_from_the_remainder(self):
        email, remainder = main._extract_email("123 Main St a@example.com")
        assert email == "a@example.com"
        assert remainder == "123 Main St"

    def test_strips_a_trailing_email_label(self):
        email, remainder = main._extract_email("123 Main St, email: a@example.com")
        assert email == "a@example.com"
        assert remainder == "123 Main St"

    def test_no_email_present(self):
        email, remainder = main._extract_email("123 Main St")
        assert email is None
        assert remainder == "123 Main St"


class TestEmailPunctuation:
    """Real bug: EMAIL_RE's tail `[\\w.-]+` also matched trailing punctuation,
    so "my email is bob@gmail.com." was captured as "bob@gmail.com." — saved as
    the customer's email and used as the confirmation recipient (a mail server
    rejects the trailing dot). Fixing the pattern frees that punctuation, so
    the remainder cleanup has to absorb it too, or a bare email stops being
    recognized as bare and the stray punctuation is saved as an ADDRESS."""

    def test_trailing_sentence_punctuation_is_not_part_of_the_email(self):
        for text in ["my email is bob@gmail.com.", "it's bob@gmail.com!", "bob@gmail.com?", "email: bob@gmail.com;"]:
            assert main._extract_email(text)[0] == "bob@gmail.com", text

    def test_a_real_address_with_a_trailing_period_after_the_email_keeps_the_address(self):
        email, remainder = main._extract_email("123 Main St, bob@gmail.com.")
        assert email == "bob@gmail.com"
        assert remainder == "123 Main St"

    def test_multi_part_domains_still_match_in_full(self):
        assert main._extract_email("a.b+tag@mail.co.uk")[0] == "a.b+tag@mail.co.uk"
        assert main._extract_email("a.b+tag@mail.co.uk.")[0] == "a.b+tag@mail.co.uk"
        assert main._extract_email("first.last@sub.domain.example.org")[0] == "first.last@sub.domain.example.org"

    def test_a_bare_email_stays_bare_with_trailing_or_wrapping_punctuation(self):
        for text in [
            "bob123@gmail.com.", "bob123@gmail.com!", "(bob123@gmail.com)",
            "<bob123@gmail.com>", '"bob123@gmail.com"', "[bob123@gmail.com]",
        ]:
            assert main._is_bare_email(text), text
            assert not main._looks_like_an_address(text), text
            assert not main._looks_like_a_first_time_address(text), text

    def test_text_without_a_real_email_is_untouched(self):
        assert main._extract_email("not an email") == (None, "not an email")
        assert main._extract_email("bob@localhost") == (None, "bob@localhost")


class TestLooksLikeAnEmail:
    def test_detects_a_real_email(self):
        assert main._looks_like_an_email("a@example.com")

    def test_plain_text_is_not_an_email(self):
        assert not main._looks_like_an_email("123 Main St")


class TestStripAddressFiller:
    def test_strips_ship_to_phrasing(self):
        assert main._strip_address_filler("ship to 456 New Ave") == "456 New Ave"
        assert main._strip_address_filler("actually please ship this to 456 New Ave") == "456 New Ave"

    def test_leaves_a_bare_address_unchanged(self):
        assert main._strip_address_filler("456 New Ave") == "456 New Ave"


class TestLooksLikeAnAddress:
    def test_a_plausible_address_passes(self):
        assert main._looks_like_an_address("123 Main St, Springfield")

    def test_rejects_a_product_id_even_with_digits(self):
        # Real bug: "order col-001" has a digit and is long enough to pass
        # the basic check, but is clearly a product reference, not an
        # address — it was getting silently saved as the shipping address.
        assert not main._looks_like_an_address("order col-001")
        assert not main._looks_like_an_address("fev-001 please")

    def test_rejects_text_with_no_digits(self):
        assert not main._looks_like_an_address("thank you")
        assert not main._looks_like_an_address("actually never mind")

    def test_rejects_text_that_is_too_short(self):
        assert not main._looks_like_an_address("no 5")

    def test_rejects_a_bare_email_even_with_a_digit(self):
        # Real bug: an email containing a digit (e.g. sukumar123@example.com)
        # has a digit and is long enough to pass the basic check, so this
        # used to be accepted as the address — _extract_email then stripped
        # the email out, left nothing behind, and the caller's
        # `address_only or address_text` fallback re-saved the raw email
        # text as the shipping address.
        assert not main._looks_like_an_address("sukumar123@example.com")

    def test_an_address_with_an_email_alongside_it_still_counts(self):
        assert main._looks_like_an_address("123 Main St, sukumar@example.com")


class TestIsBareEmail:
    def test_email_alone_is_bare(self):
        assert main._is_bare_email("sukumar@example.com")
        assert main._is_bare_email("sukumar123@example.com")

    def test_email_with_real_address_content_is_not_bare(self):
        assert not main._is_bare_email("123 Main St, sukumar@example.com")

    def test_no_email_is_not_bare(self):
        assert not main._is_bare_email("123 Main St")


class TestProductNamesAreNeverAddresses:
    """Real bug: a product name's digits ("200mg") and length passed the
    "digit and 8+ chars" address test, so with an order awaiting its address
    "I'd like to order Ibuprofen 200mg Tablets" was saved as the shipping
    address and the first product shipped to that sentence."""

    @pytest.mark.parametrize("text", [
        "Ibuprofen 200mg Tablets", "I'd like to order Ibuprofen 200mg Tablets",
        "I want Cetirizine 10mg", "paracetamol 500mg please", "Children\u2019s Paracetamol Syrup",
        "Cold & Flu Multi-Symptom Relief", "col-004",
    ])
    def test_a_product_reference_is_not_an_address(self, text):
        assert main._looks_like_an_address(text) is False
        assert main._looks_like_a_first_time_address(text) is False

    @pytest.mark.parametrize("text", [
        "123 Main Street, Hyderabad", "Flat 4, 10 Paracetamol Lane", "Order Street 5, Mumbai",
        "Plot 9, Cold Storage Road", "hyderabad",
    ])
    def test_real_addresses_that_share_words_with_products_still_pass(self, text):
        assert main._looks_like_a_first_time_address(text) is True


class TestLooksLikeAFirstTimeAddress:
    def test_a_bare_place_name_with_no_digits_counts(self):
        # Real bug: a bare place name is a completely normal answer to a
        # fresh "what's your address?" ask but has no digit, so it used to
        # fall through to the LLM — which then claimed the address was
        # saved without ever actually calling save_address.
        assert main._looks_like_a_first_time_address("hyderabad")

    def test_a_normal_address_with_digits_counts(self):
        assert main._looks_like_a_first_time_address("123 Main St")

    def test_a_product_id_does_not_count(self):
        assert not main._looks_like_a_first_time_address("col-001")

    def test_a_question_does_not_count(self):
        assert not main._looks_like_a_first_time_address("what do you mean?")
        assert not main._looks_like_a_first_time_address("where should I send it")

    def test_a_decline_does_not_count(self):
        assert not main._looks_like_a_first_time_address("no thanks")

    def test_a_real_symptom_mention_does_not_count(self):
        # Guards against a fever/cold mention being misread as an address
        # just because it showed up during the address-collection turn.
        assert not main._looks_like_a_first_time_address("I have a fever")

    def test_too_long_does_not_count(self):
        assert not main._looks_like_a_first_time_address("x" * 100)

    def test_too_short_does_not_count(self):
        assert not main._looks_like_a_first_time_address("x")

    def test_a_bare_email_does_not_count_even_without_digits(self):
        # Real bug: this fell straight through to the generic fallback at
        # the end of the function (not a question, not a decline, not a
        # symptom mention) and was accepted as a first-time address even
        # with no digits at all — the digit-based check in
        # _looks_like_an_address never even got a chance to reject it.
        assert not main._looks_like_a_first_time_address("sukumar@example.com")
        assert not main._looks_like_a_first_time_address("sukumar123@example.com")

    def test_a_bare_filler_phrase_does_not_count(self):
        # Real bug: ADDRESS_FILLER_RE's own \s+ after "to" never matches
        # with nothing following it, so _strip_address_filler left a bare
        # "ship to"/"please ship it to" intact — this generic fallback (no
        # digit required) then accepted it as a real first-time address,
        # saving and showing back the literal filler phrase as the
        # shipping address.
        for text in ["ship to", "ship it to", "please ship it to", "send it to", "deliver this to"]:
            assert not main._looks_like_a_first_time_address(text), text


class TestIsFillerOnly:
    def test_bare_filler_phrases_are_filler_only(self):
        for text in ["ship to", "ship it to", "please ship it to", "send it to", "deliver this to", "actually ship to"]:
            assert main._is_filler_only(text), text

    def test_filler_with_a_real_address_after_it_is_not_filler_only(self):
        assert not main._is_filler_only("ship to 456 New Ave")
        assert not main._is_filler_only("please ship it to 10 Downing Street")

    def test_a_real_address_alone_is_not_filler_only(self):
        assert not main._is_filler_only("123 Main St")


class TestIsAffirmative:
    def test_simple_affirmatives(self):
        for text in ["yes", "yeah", "ok", "sure", "yes please", "go ahead"]:
            assert main._is_affirmative(text), text

    def test_casual_variants_found_in_real_testing(self):
        # Real bug: these fell through to a stuck re-ask before "continue",
        # "bro", etc. were added to AFFIRMATIVE_WORDS.
        assert main._is_affirmative("ok continue bro")
        assert main._is_affirmative("sounds good")

    def test_a_message_with_any_non_affirmative_word_is_not_affirmative(self):
        # Real bug this guards against (see AFFIRMATIVE_WORDS's own
        # comment): checking ANY word used to false-positive on messages
        # that clearly aren't a plain yes.
        assert not main._is_affirmative("ok but what about the ibuprofen instead")

    def test_symptom_text_is_not_affirmative(self):
        assert not main._is_affirmative("I have a fever")


class TestWantsDifferentAddress:
    def test_rejection_phrasings_found_in_real_testing(self):
        # Real bug: these all hit the same unhelpful re-ask verbatim,
        # producing a stuck loop with no progress.
        for text in ["no new one", "i will give another address", "i will give different one", "somewhere else"]:
            assert main._wants_different_address(text), text

    def test_the_conversation_eval_phrasing_still_counts(self):
        # Real regression: MAX_ADDRESS_REJECTION_WORDS=6 was picked by only
        # checking the phrasings in this test file — conversation_eval.py's
        # own established "no, i will give a different one" is 7 words and
        # got silently broken by that cap, regressing a previously-passing
        # scripted conversation (falling through to a real, nondeterministic
        # LLM turn instead of the deterministic re-ask).
        assert main._wants_different_address("no, i will give a different one")

    def test_a_plain_address_does_not_want_a_different_one(self):
        assert not main._wants_different_address("123 Main St, Springfield")

    def test_a_long_unrelated_message_containing_a_rejection_word_does_not_count(self):
        # Real bug: unlike _declines, this had no length cap at all, so a
        # longer message asking an unrelated real question ("do you have
        # any other cold medicine options") — which just happens to
        # contain "other" — got misread as rejecting the address on file.
        text = "actually, do you have any other cold medicine options"
        assert not main._wants_different_address(text)


class TestDeclines:
    def test_short_decline_phrasings(self):
        for text in ["no", "nope", "skip", "cancel", "no thanks"]:
            assert main._declines(text), text

    def test_a_long_message_containing_a_decline_word_does_not_count(self):
        # MAX_DECLINE_WORDS guards against a longer message that happens to
        # contain "no" somewhere being misread as a decline.
        text = "no I actually think the paracetamol one sounds like a reasonable fit for me"
        assert not main._declines(text)

    def test_a_plain_affirmative_is_not_a_decline(self):
        assert not main._declines("yes please")


class TestLooksLikeOrderCancellation:
    def test_cancel_and_order_together_counts(self):
        # Real bug this guards: found live via conversation_eval.py — this
        # exact message used to be swallowed as "no, skip the confirmation
        # email" (pending_email_order_id + _declines("cancel")) instead of
        # ever reaching the real cancel_order tool.
        assert main._looks_like_order_cancellation("please cancel my order")
        assert main._looks_like_order_cancellation("can you cancel order ord-0002")

    def test_bare_cancel_alone_does_not_count(self):
        # Genuinely ambiguous with no other context — stays interpreted as
        # declining whichever pending ask is actually in front of it.
        assert not main._looks_like_order_cancellation("cancel")

    def test_order_without_cancel_does_not_count(self):
        assert not main._looks_like_order_cancellation("order fev-001")

    def test_unrelated_decline_does_not_count(self):
        assert not main._looks_like_order_cancellation("no thanks")


class TestResolveBareSelection:
    PRODUCTS = [
        {"id": "fev-001", "name": "Paracetamol 500mg Tablets"},
        {"id": "fev-002", "name": "Paracetamol Extra Strength 650mg"},
        {"id": "fev-003", "name": "Ibuprofen 200mg Tablets"},
    ]

    def test_no_products_shown_yet_resolves_to_none(self):
        assert main._resolve_bare_selection("2", None) is None
        assert main._resolve_bare_selection("2", []) is None

    def test_bare_digit_matches_by_product_id_suffix_first(self):
        # "2" matches fev-002's numeric suffix directly, which happens to
        # also be list position 2 here — see the next test for a case where
        # the two disagree and the suffix match must win.
        assert main._resolve_bare_selection("2", self.PRODUCTS) == self.PRODUCTS[1]

    def test_bare_digit_falls_back_to_list_position_when_no_suffix_matches(self):
        # Neither col-004 nor col-005 has a suffix equal to 1 — "1" must
        # still resolve, by plain list position, to the first item shown.
        cold_products = [{"id": "col-004", "name": "Cough Suppressant Syrup"}, {"id": "col-005", "name": "Guaifenesin"}]
        assert main._resolve_bare_selection("1", cold_products) == cold_products[0]

    def test_bare_digit_out_of_range_resolves_to_none(self):
        assert main._resolve_bare_selection("99", self.PRODUCTS) is None

    def test_only_filler_words_resolves_to_none(self):
        assert main._resolve_bare_selection("the item please", self.PRODUCTS) is None

    def test_ordinal_word_resolves_by_position(self):
        assert main._resolve_bare_selection("the second one", self.PRODUCTS) == self.PRODUCTS[1]
        assert main._resolve_bare_selection("third item bro", self.PRODUCTS) == self.PRODUCTS[2]

    def test_last_resolves_to_the_final_item(self):
        # Real bug: the model used to fabricate an entirely unrelated
        # product list for "last one" instead of picking the actual last
        # item shown.
        assert main._resolve_bare_selection("last one", self.PRODUCTS) == self.PRODUCTS[-1]

    def test_bare_one_resolves_to_the_first_item(self):
        assert main._resolve_bare_selection("one", self.PRODUCTS) == self.PRODUCTS[0]

    def test_unrelated_text_resolves_to_none(self):
        assert main._resolve_bare_selection("actually never mind", self.PRODUCTS) is None


class TestParseQuantity:
    @pytest.mark.parametrize("rest, expected", [
        (" order  ", 1), ("order 2 ", 2), ("order three", 3), ("order  twice", 2),
        ("order a couple of ", 2), ("order x4", 4), ("order 0 ", 0), ("order 12 ", 12),
    ])
    def test_one_quantity_cue_is_read(self, rest, expected):
        assert main._parse_quantity(rest) == expected

    @pytest.mark.parametrize("rest", [
        "order another ", "order more ", "order extra ", "order 2 and 3 ", "order two, x 3",
    ])
    def test_ambiguous_cues_are_left_to_the_model(self, rest):
        assert main._parse_quantity(rest) is None


class TestInstructionsAreNeverAddresses:
    """Real bug (Oct 23 probe): with an order awaiting its address, "make it 2"
    was accepted as the shipping address — the order was placed to "make it 2"
    and that text was saved as the customer's address for every later order."""

    @pytest.mark.parametrize("text", [
        "make it 2", "actually just 1", "make that 2 please", "change it to 2", "one more", "x2", "2 please",
        "actually give me paracetamol instead", "wait, I changed my mind", "never mind, forget it", "let's do 2",
        "I want 2 of them", "i meant 2", "can you make it 2", "no wait, just one", "make it twice",
    ])
    def test_a_change_of_mind_or_quantity_is_not_an_address(self, text):
        assert main._looks_like_an_address(text) is False
        assert main._looks_like_a_first_time_address(text) is False

    @pytest.mark.parametrize("text", [
        "No. 12, MG Road, Hyderabad", "No 5 Park Street", "Flat 2, Rose Lane", "2 Just Street, Pune",
        "123 Main Street, Springfield", "10 High St, Leeds", "hyderabad", "Plot 9, Cold Storage Road",
        "H.No 4-5-6, Banjara Hills",
    ])
    def test_real_addresses_still_pass(self, text):
        assert main._looks_like_a_first_time_address(text) is True


class TestAnOrderSentenceNamingADrugIsNotAnAddress:
    """Real bug (Oct 24): with an order waiting, "order ibuprofen 400mg" (a
    strength we don't stock) matched no catalog product, so it was saved as the
    shipping address and the waiting order was placed to that text."""

    @pytest.mark.parametrize("text", [
        "order ibuprofen 400mg", "buy paracetamol 1000mg", "I want ibuprofen 400mg", "give me cetirizine 20mg",
        "please order Ibuprofen 400mg", "get me paracetamol 500mg x2",
    ])
    def test_it_is_refused(self, text):
        assert main._looks_like_an_address(text) is False
        assert main._looks_like_a_first_time_address(text) is False

    @pytest.mark.parametrize("text", [
        "Order Street 5, Mumbai", "Buy Lane 12, Delhi", "12 Order Road, Pune", "Flat 4, 10 Paracetamol Lane",
        "Get Me Nagar 400001",
    ])
    def test_real_addresses_that_start_like_an_order_still_pass(self, text):
        assert main._looks_like_a_first_time_address(text) is True


class TestNonLatinAddressesAreAddresses:
    """Real bug (Oct 29): the "conversational words" check tokenised Latin letters
    only, so "7 బాగ్ లింగంపల్లి, హైదరాబాద్" reduced to the token "7" and was refused
    as "just a small number" — no Telugu or Devanagari address with a short house
    number could ever be accepted."""

    @pytest.mark.parametrize("text", [
        "7 బాగ్ లింగంపల్లి, హైదరాబాద్", "12 गांधी नगर, दिल्ली", "5 முதல் தெரு, சென்னை", "3 Café Straße, München",
    ])
    def test_a_non_latin_address_with_a_short_number_passes(self, text):
        assert main._looks_like_a_first_time_address(text) is True
        assert main._is_not_an_address_phrase(text) is False

    @pytest.mark.parametrize("text", ["make it 2", "one more", "2 please", "x2", "actually just 1"])
    def test_the_conversational_phrases_are_still_refused(self, text):
        assert main._is_not_an_address_phrase(text) is True


class TestFillerWordsAndPunctuationAreNeverAddresses:
    """Real bugs (found by a stateful fuzz, Nov 2): with an order waiting for its
    address, "hmm" and "later" were saved as the shipping address and the order
    placed to them, and so was "..." — the bare-place-name fallback accepted any
    short text."""

    @pytest.mark.parametrize("text", [
        "hmm", "later", "thanks", "...", "?!", "💊", "ok", "what", "idk", "hello", "stop", "maybe", "not now", "bye", "k", "wow", "sorry",
    ])
    def test_it_is_not_an_address(self, text):
        assert main._looks_like_a_first_time_address(text) is False
        assert main._is_not_an_address_phrase(text) is True

    @pytest.mark.parametrize("text", [
        "Hyderabad", "hyderabad", "Pune", "Cool Road 5, Pune", "Good Street 12", "Right Lane, Delhi", "Wow Nagar, Mumbai", "Stop 4 Road",
    ])
    def test_real_places_and_streets_with_such_words_still_pass(self, text):
        assert main._looks_like_a_first_time_address(text) is True


class TestSentencesAnswersAndCommandsAreNeverAddresses:
    """Real bugs (found Nov 5 by a fuzz invariant: "the saved address must be one the
    customer actually gave"): with an order waiting for its address, orders were
    shipped to "adult", "dry", "order it", "reorder that", "good morning", "send me
    the receipt", "for myself", "show me all your products", "my 4 year old has a
    cold", "ordr ibuprofin 200 mg" and a romanised Telugu symptom sentence."""

    @pytest.mark.parametrize("text", [
        "adult", "child", "dry", "wet", "chesty", "myself", "for myself", "order it", "order that", "buy it", "same again",
        "the first one", "both of them", "the last one", "reorder that", "cancel my last order", "good morning", "good evening",
        "send me the receipt", "show me all your products", "tell me more", "give me the list", "compare them",
        "my 4 year old has a cold", "my wife has a fever", "ordr ibuprofin 200 mg", "naaku jvaram undi", "मुझे बुखार है",
        "నాకు జ్వరం ఉంది", "what is my address", "who are you", "I want it", "yes please", "not sure",
    ])
    def test_it_is_not_an_address(self, text):
        assert main._looks_like_a_first_time_address(text) is False, text

    @pytest.mark.parametrize("text", [
        "Hyderabad", "hyderabad", "Pune", "Secunderabad", "Banjara Hills", "Jubilee Hills, Hyderabad", "Park Street", "Kolkata",
        "Bay of Bengal", "The Mall", "Isle of Man", "12 Khansi Road, Bachha Nagar", "No. 12, MG Road", "Flat 4, Rose Lane, Delhi",
        "10 Cold Storage Road", "5 Dry Creek Road", "7 Adult Education Lane", "3 Order Street, Mumbai", "Good Street 12",
    ])
    def test_real_places_and_streets_still_pass(self, text):
        assert main._looks_like_a_first_time_address(text) is True, text

    def test_the_stored_address_is_never_changed_by_the_checks(self):
        # the normalisers are used to LOOK at the text, never to rewrite it
        assert main._looks_like_a_first_time_address("12 Ibuprofin Road, Pune") is True


class TestACommandWordInANumberedStreetIsStillAnAddress:
    @pytest.mark.parametrize("text", ["123 Cancel Reorder Rd", "5 Reorder Street, Pune", "10 Cancel Lane", "12 Good Morning Road"])
    def test_it_passes(self, text):
        assert main._looks_like_a_first_time_address(text) is True


class TestDozensAndNegativeQuantities:
    """Real bugs (Nov 10): "order a dozen ibuprofen" ordered ONE with no word
    about the limit (the customer asked for 12), and "order -1 ibuprofen"
    quietly ordered one as if 1 had been asked."""

    @pytest.mark.parametrize("rest, expected", [
        ("a dozen", 12), ("dozen", 12), ("half a dozen", 6), ("half dozen", 6),
        ("two dozen", 12), ("3 dozen", 12),
    ])
    def test_dozens(self, rest, expected):
        assert main._parse_quantity(rest) == expected

    @pytest.mark.parametrize("rest", ["-1", " -2 ", "-5 boxes"])
    def test_a_negative_quantity_is_reported_invalid_not_read_as_positive(self, rest):
        assert main._parse_quantity(rest) == 0

    @pytest.mark.parametrize("rest, expected", [("- 2 boxes", 2), ("x3", 3), ("", 1)])
    def test_dashes_that_are_not_minus_signs_are_left_alone(self, rest, expected):
        assert main._parse_quantity(rest) == expected


class TestQuantitiesAreNotAddresses:
    """Real bug (Nov 10): with an order waiting for its address, "in 3 days",
    "for 2 weeks", "5 years old", "650 mg tablets", "20 dollars", "every 6
    hours" all passed as the shipping address (a digit and 8+ characters)."""

    @pytest.mark.parametrize("text", [
        "in 3 days", "for 3 days", "2 days ago", "fever 3 days", "650 mg tablets", "after 5 pm", "tomorrow at 10 am",
        "for 2 weeks", "in 2 hours", "20 dollars", "100 rupees", "5 tablets a day", "every 6 hours", "1 month old baby",
        "5 years old", "25 years", "38.5 degrees",
    ])
    def test_not_an_address(self, text):
        assert not main._looks_like_an_address(text), text
        assert not main._looks_like_a_first_time_address(text), text

    @pytest.mark.parametrize("text", [
        "22 MG Road", "22 mg road, bangalore", "12 Old Kent Road", "7 Times Square, New York", "12 C Block, Rohini",
        "5 Hours Lane, Leeds", "1 Tab Marg", "3rd Main, 5th Cross, HSR", "flat 4b, 22 mg road bangalore 560001",
        "10 Oak Lane, Leeds", "12 Baker Street",
    ])
    def test_real_addresses_that_contain_a_unit_looking_word_still_pass(self, text):
        assert main._looks_like_an_address(text), text


class TestAddressLeadInsAndTrailers:
    """Real bug (Nov 10): "Deliver to: 12 Baker Street" was saved with its lead-in
    ("Shipping to: Deliver to: 12 Baker Street"), "...London please" kept the
    "please", and "my address is 12 Baker Street" was not recognised as an
    address at all (it looks like a statement about the customer)."""

    @pytest.mark.parametrize("text, expected", [
        ("Deliver to: 12 Baker Street, London", "12 Baker Street, London"),
        ("deliver to 12 Baker Street, London", "12 Baker Street, London"),
        ("ship it to 12 Baker Street, London please", "12 Baker Street, London"),
        ("my address is 12 Baker Street, London", "12 Baker Street, London"),
        ("The shipping address is 12 Baker Street, London.", "12 Baker Street, London."),
        ("Address: 12 Baker Street, London, thanks", "12 Baker Street, London"),
        ("12 Baker Street, London", "12 Baker Street, London"),
    ])
    def test_strip(self, text, expected):
        assert main._strip_address_filler(text) == expected

    @pytest.mark.parametrize("text", ["my address is 12 Baker Street, London", "Deliver to: 12 Baker Street, London"])
    def test_recognised_as_addresses(self, text):
        assert main._looks_like_an_address(text)

    def test_a_first_time_bare_place_after_a_lead_in(self):
        assert main._looks_like_a_first_time_address("my address is Hyderabad")

    @pytest.mark.parametrize("text", ["my address is", "deliver to:", "address:", "my shipping address is"])
    def test_a_lead_in_alone_is_not_an_address(self, text):
        assert main._is_filler_only(text)
        assert not main._looks_like_a_first_time_address(text)


class TestAnAgeIsNotAQuantity:
    """Real bug (Nov 12): "order ibuprofen for my 5 year old" ordered FIVE (capped to
    two) and "my 2 year old has a fever, I want ibuprofen" ordered two."""

    @pytest.mark.parametrize("rest", [
        "for my 5 year old", "for my 2 year old", "my 6 months old", "for my 10yo", "i'm 30", "for my 3 yr old",
        "for my five year old",
    ])
    def test_an_age_leaves_the_default_quantity(self, rest):
        assert main._parse_quantity(rest) == 1

    @pytest.mark.parametrize("rest, expected", [("2 for my 5 year old", 2), ("for my 5 year old x3", 3), ("two for my 4 yo", 2)])
    def test_a_real_quantity_next_to_an_age_still_counts(self, rest, expected):
        assert main._parse_quantity(rest) == expected


class TestSoreThroatNote:
    """Real gap (Nov 13, real model): "sore throat" got the cold list (cetirizine
    "relieves runny nose...") as if it treated the throat; none of our product
    information mentions throat relief."""

    LIST = (
        "Here's what I'd recommend:\n\n- Cetirizine 10mg Antihistamine Tablets (col-001) — Relieves runny nose.\n\n"
        "Which one would you like to try?"
    )

    def _screen(self, user_texts, reply=None):
        messages = [{"role": "user", "content": t} for t in user_texts]
        reply = reply or self.LIST
        messages.append({"role": "assistant", "content": reply})
        return main._screen_recommendation("s-throat", reply, messages)

    @pytest.mark.parametrize("texts", [
        ["sore throat", "adult"], ["I have a sore throat and a runny nose", "myself"], ["my throat hurts", "adult"],
        ["strep throat?", "adult"],
    ])
    def test_a_throat_recommendation_says_nothing_here_mentions_throat_relief(self, texts):
        assert main.SORE_THROAT_NOTE in self._screen(texts)

    @pytest.mark.parametrize("texts", [["runny nose", "adult"], ["blocked nose", "myself"], ["fever", "adult"]])
    def test_other_symptoms_get_no_note(self, texts):
        assert main.SORE_THROAT_NOTE not in self._screen(texts)

    def test_it_is_added_once_and_only_to_a_recommendation(self):
        once = self._screen(["sore throat", "adult"])
        assert once.count(main.SORE_THROAT_NOTE) == 1
        assert main.SORE_THROAT_NOTE not in self._screen(["sore throat"], reply="Is this cold for a child, or an adult?")

    def test_an_old_throat_mention_does_not_decorate_a_later_unrelated_recommendation(self):
        texts = ["sore throat", "thanks", "ok", "hello", "fever", "adult"]
        assert main.SORE_THROAT_NOTE not in self._screen(texts)


class TestMoreWaysOfBackingOut:
    """Real gap (Nov 14): only "nevermind" (one word) backed out of an order waiting
    for its address. "never mind", "stop", "forget it" went to the model, the
    order stayed pending, and the next address-like message shipped it."""

    @pytest.mark.parametrize("text", [
        "never mind", "Never Mind!", "nevermind", "stop", "STOP", "please stop", "forget it", "forget that",
        "leave it", "drop it", "I changed my mind", "changed my mind", "not interested", "no thanks", "not now",
    ])
    def test_declines(self, text):
        assert main._declines(text), text

    @pytest.mark.parametrize("text", [
        "12 Baker Street, London", "I don't want that address", "yes please", "hello", "what is the price",
        "forget about it and ship to 12 Baker Street, London",      # too long to be a bare decline
    ])
    def test_does_not_decline(self, text):
        assert not main._declines(text), text


class TestAnswerWordsBeforeAnAddress:
    """Real bug (Nov 15): answering "ship to this address or a different one?" with
    "no, send it to 5 Oak Lane, Leeds" saved, and printed on the receipt, the whole
    sentence; "set my address as 7 Elm Rd, York please" kept the "please"."""

    @pytest.mark.parametrize("text, expected", [
        ("no, send it to 5 Oak Lane, Leeds", "5 Oak Lane, Leeds"),
        ("nope, 5 Oak Lane, Leeds", "5 Oak Lane, Leeds"),
        ("actually 5 Oak Lane, Leeds", "5 Oak Lane, Leeds"),
        ("no send it to 5 Oak Lane", "5 Oak Lane"),
        ("Okay, 5 Oak Lane", "5 Oak Lane"),
        ("well, 4 Oak Rd", "4 Oak Rd"),
        ("yes, ship to 5 Oak Lane, Leeds please", "5 Oak Lane, Leeds"),
        ("7 Elm Rd, York please", "7 Elm Rd, York"),
    ])
    def test_stripped(self, text, expected):
        assert main._strip_address_filler(text) == expected

    @pytest.mark.parametrize("text", [
        "No. 5 Oak St, Leeds", "No 5, Oak Street", "Nowhere Street 5, Leeds", "Nope Road 12", "Yes Street 3, Leeds",
        "Well Street 4, Leeds", "10 Downing Street SW1A 2AA",
    ])
    def test_real_addresses_that_begin_with_such_words_are_untouched(self, text):
        assert main._strip_address_filler(text) == text


class TestMoreWaysToChangeAWaitingQuantity:
    """Found Nov 19: with an order waiting for its address, "actually 2", "2 please",
    "make it a dozen", "double it" and "add one more" went to the model and changed nothing
    (and "make it -1" was not recognised)."""

    @pytest.mark.parametrize("text, current, expected", [
        ("actually 2", 1, 2), ("no, 2", 1, 2), ("ok 3", 1, 3), ("2 please", 1, 2), ("two pls", 1, 2),
        ("make it a dozen", 1, 12), ("make it dozen", 1, 12), ("make it -1", 1, -1),
        ("double it", 1, 2), ("double that", 2, 4), ("add one more", 1, 2), ("one more", 1, 2), ("and one more please", 2, 3),
        ("make it 2", 1, 2), ("just 1", 2, 1), ("x2", 1, 2),
    ])
    def test_changes(self, text, current, expected):
        assert main._quantity_change(text, current) == expected

    @pytest.mark.parametrize("text", [
        "2", "12", "2 Baker Street", "12 Baker Street, London", "actually, I have a headache", "one more thing",
        "double", "I want to know more", "more", "please", "5 Oak Lane, Leeds please",
    ])
    def test_things_that_are_not_a_quantity_change(self, text):
        assert main._quantity_change(text, 1) is None, text

    def test_a_relative_change_needs_a_current_quantity(self):
        assert main._quantity_change("one more") is None


class TestAnAgreementBeforeAnAddress:
    """Found Dec 1: answering "ship to this address, or a different one?" with "yes, but send it to 5 Oak
    Lane, Leeds" saved the WHOLE sentence ("but send it to 5 Oak Lane, Leeds") as the shipping address — what is
    printed on the receipt and used for the order. Same for "yes ship it to X", "yes but use X instead",
    "yes, my address is X now"."""

    @pytest.mark.parametrize("text", [
        "yes, but send it to 5 Oak Lane, Leeds", "yes ship it to 5 Oak Lane, Leeds", "yes but use 5 Oak Lane, Leeds instead",
        "yes, my address is 5 Oak Lane, Leeds now", "ok, send to 5 Oak Lane, Leeds", "sure, 5 Oak Lane, Leeds", "use 5 Oak Lane, Leeds",
        "ok but ship to 5 Oak Lane, Leeds please", "yes, but 5 Oak Lane, Leeds", "alright, put 5 Oak Lane, Leeds",
    ])
    def test_only_the_address_is_kept(self, text):
        assert main._strip_address_filler(text) == "5 Oak Lane, Leeds"

    @pytest.mark.parametrize("text", [
        "12 Baker Street, London", "10 Downing Street SW1A 2AA", "Now Lane 5, Leeds", "Then Street 4", "Today Avenue 2, York",
        "Fine Street 3, Leeds", "But Lane 2", "Yes Street 3, Leeds", "Use Lane 7", "Put Street 8", "5 Fine Road, Leeds", "12 Sure Lane",
        "22 Ok Street", "Sure Road 5, Leeds", "No. 5 Oak St, Leeds",
    ])
    def test_a_real_address_is_never_altered(self, text):
        assert main._strip_address_filler(text) == text


class TestMoreWaysToSayYes:
    """Found Dec 1: with "ship to the address on file, or a different one?" open, "ship it", "same address", "use
    that address", "go for it", "absolutely", "of course", "confirmed", "y" and the Hindi / Telugu "haan", "theek hai",
    "avunu" all got the generic re-ask or the model. Loose words ("thanks", "one", "that") must NOT become a yes."""

    @pytest.mark.parametrize("text", [
        "y", "go for it", "confirmed", "ship it", "ship there", "yes ship there", "use that address", "same address", "same one", "that one",
        "the same", "absolutely", "of course", "definitely", "i confirm", "ok ship it", "haan", "ji haan", "haan ji", "theek hai", "sahi hai",
        "sare", "avunu", "sure, why not", "yes use that address", "ok go for it", "Yes!!", "ok bro", "YES PLEASE",
        "yes", "yes please", "ok", "sounds good", "proceed", "fine",
    ])
    def test_a_yes(self, text):
        assert main._is_affirmative(text), text

    @pytest.mark.parametrize("text", [
        "thank you", "thanks", "thanks a lot", "one", "two", "that", "same thing", "use", "address", "ship", "there", "here", "you", "now",
        "i", "for", "of", "hai", "no", "not that one", "not the same", "different address", "ship it to 5 Oak Lane", "use 5 Oak Lane",
        "same address but different city", "yes but not now", "ok but what about ibuprofen", "that one is wrong", "why", "how", "wait",
        "maybe", "I don't know", "let me think", "one more", "hello", "hi", "bye", "ok thanks", "yes thanks", "thank you very much",
    ])
    def test_not_a_yes(self, text):
        assert not main._is_affirmative(text), text

    @pytest.mark.parametrize("text", ["wrong address", "that's wrong", "incorrect", "that's my old address", "outdated address"])
    def test_an_address_that_is_wrong_is_a_rejection(self, text):
        assert main._wants_different_address(text), text


@pytest.mark.parametrize("text", ["order ibuprofen for my 5 year old", "my old man has a fever", "my 80 year old father has a cold"])
def test_the_word_old_alone_does_not_reject_the_address(text):
    # my first draft added "old" to the rejection words and broke "order ibuprofen for my 5 year old"
    assert not main._wants_different_address(text), text


class TestHindiAndTeluguDeclines:
    """Found Dec 3: "nahi chahiye" (I don't want it), the everyday Hindi "nahi" (no), "mat bhejo" (don't send), "rehne do"
    (leave it) went to the model and left the question open. Best-effort words; a native speaker should review them."""

    @pytest.mark.parametrize("text", [
        "nahi", "nahin", "nhi", "nahi chahiye", "nahin chahiye", "mat bhejo", "rehne do", "zaroorat nahi", "jarurat nahi",
        "baad mein", "vaddu", "kaadu", "no", "nope", "later",
    ])
    def test_declines(self, text):
        assert main._declines(text), text

    @pytest.mark.parametrize("text", [
        "12 Baker Street, London", "yes", "haan", "theek hai", "ji haan", "hello", "order ibuprofen", "I have a fever", "the bad address",
        "what is baad", "ibuprofen dose please",
    ])
    def test_does_not_decline(self, text):
        assert not main._declines(text), text
