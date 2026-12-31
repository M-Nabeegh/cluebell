"""Network-isolated dialogue and transport tests. No model weights needed."""
import unittest
import base64
from unittest.mock import patch

from aiohttp import WSServerHandshakeError
from aiohttp.test_utils import TestClient, TestServer
from desk import Call, Desk, ITEMS, MODEL, TRAINING
from replay import headers, SID, KEY, HOST
from server import Endpoint, FORMAT, Stream, create_app
from speech import FRAME, SILENCE


class Dialogues(unittest.TestCase):
    def setUp(self):
        self.desk = Desk()
        self.addCleanup(self.desk.close)
        self.call = Call(self.desk)

    def test_model_paraphrases(self):
        cases = {"can you repeat the number": "repeat", "i really have no idea": "skip",
                 "let's start over": "reset", "please hang up": "end", "please get me a person": "staff"}
        for text, expected in cases.items():
            self.assertNotIn(text, TRAINING[expected])
            self.assertEqual(MODEL.predict(text), expected, text)

    def test_questions_follow_information(self):
        self.assertIn("picture", self.call.respond("black backpack"))
        self.assertEqual(len(self.call.matches), 6)
        self.assertIn("Where", self.call.respond("actually blue"))
        self.assertEqual(len(self.call.matches), 3)
        self.call.respond("train station")
        self.assertEqual(self.call.facts["place"], "station")

    def test_no_match_and_match_same_prompt(self):
        for suffix in ("star", "sun"):
            self.assertEqual(Call(self.desk).respond("black backpack "+suffix),
                             "Where do you last remember having it?")

    def test_inventory_coverage(self):
        for item in ITEMS.values():
            for omit in ("place", "color", "feature", None):
                desc = {k:v for k,v in item.items() if k != omit}
                call = Call(self.desk)
                call.respond(" ".join(desc.values()))
                call.respond("yes")
                candidates = [i for i, attrs in ITEMS.items() if desc.items() <= attrs.items()]
                expected = candidates[0] if len(candidates)==1 else None
                self.assertEqual(self.desk.read(call.ref)["possible"], expected)

    def test_conflicting_facts_retained_for_repair(self):
        self.call.respond("black or blue backpack at the library with a star")
        self.assertEqual(self.call.stage, "color")
        self.assertEqual(self.call.facts, {"kind":"backpack", "mark":"star", "place":"library"})
        self.assertFalse(self.call.ref)
        self.call.respond("black")
        self.call.respond("yes")
        self.assertEqual(self.desk.read(self.call.ref)["possible"], "A01")

    def test_negations(self):
        for phrase in ("no star", "I don't have a star", "it wasn't a star", "without a star", "not a star"):
            with self.subTest(phrase=phrase):
                call = Call(self.desk)
                call.respond("black backpack at the library with "+phrase)
                self.assertNotIn("mark", call.facts)
                call.respond("skip")
                call.respond("yes")
                self.assertIsNone(self.desk.read(call.ref)["possible"])

    def test_changes_kind(self):
        self.call.respond("black backpack star library")
        self.call.respond("No, a blue bottle at the cafe with a tree")
        self.assertEqual(self.call.facts, {"kind":"bottle", "color":"blue", "mark":"tree", "place":"cafe"})
        self.call.respond("not a bottle it was a backpack")
        self.assertEqual(self.call.facts, {"kind":"backpack"})

    def test_correction_and_repeat(self):
        self.call.respond("black backpack star library")
        self.call.respond("no it was a moon")
        self.assertIsNone(self.call.ref)
        reply = self.call.respond("yes")
        self.assertEqual(self.call.respond("please say that again"), reply)
        self.assertRegex(self.call.ref, r"^\d{6}$")
        self.assertNotIn("A03", reply)
        self.assertEqual(self.desk.read(self.call.ref)["possible"], "A03")
        self.assertEqual(self.desk.db.execute("SELECT count(*) FROM cases").fetchone()[0], 1)

    def test_explicit_field_repair_reopens_only_that_clue(self):
        self.call.respond("black backpack star library")
        reply = self.call.respond("I want to change the color")
        self.assertIn("main color", reply)
        self.assertEqual(self.call.stage, "color")
        self.assertEqual(self.call.facts, {"kind": "backpack", "mark": "star", "place": "library"})
        self.assertEqual(self.call.disputed, {"color"})
        self.assertIsNone(self.call.ref)

        self.call.respond("blue")
        self.assertEqual(self.call.stage, "review")
        self.assertEqual(self.call.facts["color"], "blue")
        self.call.respond("yes")
        self.assertEqual(self.desk.read(self.call.ref)["possible"], "A08")

    def test_field_repair_with_value_stays_atomic(self):
        self.call.respond("black backpack star library")
        self.call.respond("change color to blue")
        self.assertEqual(self.call.stage, "review")
        self.assertEqual(self.call.facts["color"], "blue")
        self.assertIsNone(self.call.ref)

    def test_item_repair_clears_stale_clues(self):
        self.call.respond("black backpack star library")
        self.call.respond("the item is wrong")
        self.assertEqual(self.call.stage, "kind")
        self.assertEqual(self.call.facts, {})
        self.call.respond("bottle")
        self.assertEqual(self.call.facts, {"kind": "bottle"})

    def test_field_request_guards_and_context(self):
        for phrase in ("That's the correct color", "Don't change the color"):
            call = Call(self.desk)
            call.respond("black backpack star library")
            original = call.facts.copy()
            call.respond(phrase)
            self.assertEqual(call.facts, original, phrase)
            self.assertNotEqual(call.stage, "end", phrase)

        call = Call(self.desk)
        call.respond("black backpack star library")
        call.respond("I want to change the color of my backpack")
        self.assertEqual(call.stage, "color")
        self.assertNotIn("color", call.facts)

        # One bounded ASR confusion ("plain" for "change") still reaches
        # the explicit repair path without treating plain as a pattern.
        call = Call(self.desk)
        call.respond("black backpack star library")
        call.respond("can i plain the color")
        self.assertEqual(call.stage, "color")
        self.assertNotIn("color", call.facts)

    def test_multi_field_request_clears_each_pending_clue(self):
        self.call.respond("black backpack star library")
        self.call.respond("change the color and the pattern")
        self.assertEqual(self.call.stage, "color")
        self.assertEqual(self.call.disputed, {"color", "mark"})
        self.assertNotIn("color", self.call.facts)
        self.assertNotIn("mark", self.call.facts)
        self.call.respond("blue")
        self.assertEqual(self.call.stage, "mark")
        self.call.respond("a moon")
        self.assertEqual(self.call.stage, "review")
        self.assertEqual(self.call.facts["mark"], "moon")

    def test_post_receipt_field_repair_stays_with_staff(self):
        self.call.respond("black backpack star library")
        self.call.respond("yes")
        reference = self.call.ref
        case = self.call.desk.read(reference)
        reply = self.call.respond("change the color")
        self.assertIn("staff", reply.lower())
        self.assertEqual(self.call.stage, "receipt")
        self.assertEqual(self.call.ref, reference)
        self.assertEqual(self.call.desk.read(reference), case)

    def test_abstain_and_expire(self):
        self.call.respond("purple backpack heart library")
        self.call.respond("yes")
        self.assertIsNone(self.desk.read(self.call.ref)["possible"])
        with patch("desk.time.time", return_value=10**11):
            self.assertIsNone(self.desk.read(self.call.ref))

    def test_manual_only(self):
        self.call.respond("black backpack star library")
        self.call.respond("staff")
        self.call.respond("yes")
        self.assertIsNone(self.desk.read(self.call.ref)["possible"])

    def test_no_actual_summary(self):
        for text in ("no", "help", "yes [unk]"):
            c = Call(self.desk)
            c.respond("black backpack star library")
            c.respond(text)
            self.assertIsNone(c.ref)
            if text != "yes [unk]":
                c.respond("yes")
                self.assertIsNone(c.ref)

    def test_no_personal_free_text(self):
        self.call.respond("black backpack with a star library SECRET")
        self.call.respond("yes")
        self.assertNotIn("SECRET", str(self.desk.read(self.call.ref)).upper())

    def test_sessions_isolated(self):
        self.call.respond("blue backpack")
        other = Call(self.desk)
        other.respond("red bottle")
        self.assertEqual(self.call.facts, {"kind":"backpack", "color":"blue"})

    def test_cancel_overrides_noun(self):
        self.call.respond("black backpack star library")
        self.call.respond("cancel my backpack")
        self.assertEqual(self.call.stage, "end")
        self.assertIsNone(self.call.ref)

    def test_only_incoming_speech_starts_turn(self):
        detector = Endpoint()
        for _ in range(20):
            self.assertEqual(detector.feed(SILENCE), (None,None))
        for _ in range(2):
            self.assertEqual(detector.feed(bytes(160)), (None,None))
        self.assertEqual(detector.feed(bytes(160))[0], "onset")
        for _ in range(26):
            self.assertIsNone(detector.feed(SILENCE)[0])
        self.assertEqual(detector.feed(SILENCE)[0], "turn")


class SpeechStub:
    def say(self, text):
        return SILENCE*8


class Boundary(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.desk = Desk()
        app = create_app(host=HOST, token=KEY, speech=SpeechStub(), desk=self.desk)
        self.client = TestClient(TestServer(app, host="127.0.0.1"))
        await self.client.start_server()
        self.addAsyncCleanup(self.client.close)

    async def test_signed_only(self):
        self.assertEqual((await self.client.get("/")).status, 404)
        self.assertEqual((await self.client.get("/sample/0")).status, 404)
        self.assertEqual((await self.client.post("/voice", data={"CallSid":"CA"})).status, 403)
        self.assertEqual((await self.client.post("/voice", data={"CallSid":"different"},
                          headers=headers("/voice", {"CallSid":"CA"}))).status, 403)
        with self.assertRaises(WSServerHandshakeError) as error:
            await self.client.ws_connect("/stream")
        self.assertEqual(error.exception.status,403)
        with self.assertRaises(WSServerHandshakeError):
            await self.client.ws_connect("/stream?fake=yes",headers=headers("/stream"))

    async def test_fails_closed(self):
        for config in ({"host":"demo.invalid"}, {"host":"foo.invalid/x","token":KEY}):
            with self.assertRaises(ValueError):
                create_app(**config)

    async def start_ws(self,fmt=FORMAT):
        ws = await self.client.ws_connect("/stream",headers=headers("/stream"))
        await ws.send_json({"event":"start","streamSid":SID,
                            "start":{"streamSid":SID,"mediaFormat":fmt}})
        return ws

    async def test_bad_format(self):
        ws = await self.start_ws(dict(FORMAT,sampleRate=16000))
        self.assertEqual((await ws.receive()).data,1008)

    async def test_no_typed_input_on_signed_stream(self):
        ws = await self.start_ws()
        self.assertEqual((await ws.receive_json())["event"],"media")
        self.assertEqual((await ws.receive_json())["event"],"mark")
        await ws.send_json({"event":"type","streamSid":SID,"text":"yes"})
        self.assertEqual((await ws.receive()).data,1008)

    async def test_dtmf_barge_in(self):
        ws = await self.start_ws()
        await ws.receive_json()
        first = await ws.receive_json()
        await ws.send_json({"event":"dtmf","streamSid":SID,"dtmf":{"digit":"1"}})
        self.assertEqual((await ws.receive_json())["event"],"clear")
        await ws.send_json(first)
        self.assertEqual((await ws.receive_json())["event"],"media")
        self.assertEqual((await ws.receive_json())["mark"]["name"],"turn-2")
        await ws.send_json({"event":"stop","streamSid":SID})
        self.assertEqual((await ws.receive()).data,1000)

    async def test_interrupted_review(self):
        class Sink:
            async def send_json(self, data):
                pass
        async def fake(*args):
            return SILENCE
        for phrase in ("yes.", "yes  please", "yes"):
            stream = Stream(Sink(),self.desk,fake)
            stream.sid = SID
            await stream.respond("black backpack star library")
            old = stream.mark
            await stream.interrupt()
            await stream.handle({"event":"mark","streamSid":SID,"mark":{"name":old}})
            await stream.respond(phrase)
            self.assertIsNone(stream.call.ref)
            await stream.playback
            await stream.handle({"event":"mark","streamSid":SID,"mark":{"name":stream.mark}})
            await stream.respond(phrase)
            await stream.playback
            self.assertTrue(stream.call.ref)

    async def test_type_discards_partial_utterance(self):
        class Sink:
            async def send_json(self, data):
                pass
        async def fake(*args):
            return SILENCE
        stream = Stream(Sink(), self.desk, fake, demo=True)
        stream.sid = SID
        await stream.receive_audio(bytes(580))
        self.assertTrue(stream.endpoint.active)
        self.assertTrue(stream.tail)
        await stream.handle({"event":"type", "text":"black backpack", "streamSid":SID})
        await stream.playback
        self.assertFalse(stream.endpoint.active)
        self.assertFalse(stream.tail)


class NaturalRepairs(unittest.TestCase):
    def setUp(self):
        self.call = Call(Desk())
        self.addCleanup(self.call.desk.close)

    def test_discourse_no(self):
        self.call.respond("black backpack cafe star")
        self.call.respond("No, at the library")
        self.assertEqual(self.call.facts["place"],"library")
        for correction in ("No, moon","No, there was a moon", "no it was a moon"):
            self.call.respond("star")
            self.call.respond(correction)
            self.assertEqual(self.call.facts["mark"],"moon")

    def test_negative_list(self):
        for text in ("there was no star or moon", "no star or moon"):
            self.call.respond("black backpack moon library")
            self.call.respond(text)
            self.assertNotIn("mark",self.call.facts)

    def test_unknown_is_local(self):
        self.call.respond("backpack")
        self.call.respond("I don't know the color but it has a star")
        self.assertIn("color",self.call.skipped)
        self.assertEqual(self.call.facts["mark"],"star")
        self.assertNotEqual(self.call.stage,"color")

    def test_more_confirmations(self):
        for text in ("that is correct","that's correct"):
            c = Call(self.call.desk)
            c.respond("blue backpack star station")
            c.respond(text,played=False)
            self.assertFalse(c.ref)
            c.respond(text,played=True)
            self.assertFalse(c.ref)
            c.respond("yes", played=True)
            self.assertTrue(c.ref)

    def test_incorrect_never_confirms(self):
        for text in ("incorrect", "that's incorrect", "that is incorrect"):
            c = Call(self.call.desk)
            c.respond("blue backpack star station")
            c.respond(text, played=True)
            self.assertFalse(c.ref, text)
            c.respond("yes", played=True)
            self.assertTrue(c.ref, text)

    def test_short_help(self):
        self.assertIn("skip", self.call.respond("help"))

    def test_excluding_different_values_preserves_report(self):
        self.call.respond("black backpack moon library")
        before = self.call.facts.copy()
        for denial in ("actually it's not a bottle", "actually no star", "No, not a star", "no star"):
            self.call.respond(denial)
            self.assertEqual(self.call.facts,before)

    def test_ambiguous_bare_no(self):
        self.call.respond("black backpack star library")
        self.call.respond("no moon")
        self.assertEqual(self.call.stage,"mark")
        self.assertIn("mark",self.call.blocked)
        self.call.respond("moon")
        self.assertEqual(self.call.facts["mark"],"moon")
        self.assertNotIn("mark",self.call.blocked)

    def test_no_without_punctuation(self):
        self.call.respond("black backpack star library")
        self.call.respond("no my backpack was blue")
        self.assertEqual(self.call.facts["color"],"blue")
        self.assertEqual(self.call.facts["kind"],"backpack")
        self.call.respond("no wait it was a moon")
        self.assertEqual(self.call.facts["mark"],"moon")

    def test_clause_boundaries(self):
        self.call.respond("backpack")
        self.call.respond("I'm not sure, a star")
        self.assertEqual(self.call.facts["mark"],"star")
        self.call.respond("There was no sticker, it is black")
        self.assertEqual(self.call.facts["color"],"black")
        self.call.respond("It wasn’t a star")
        self.assertNotIn("mark",self.call.facts)

    def test_no_turn_budget_cutoff(self):
        for _ in range(25):
            self.call.respond("")
        self.call.respond("black backpack star library")
        self.call.respond("yes")
        self.assertTrue(self.call.ref)
        self.assertIn("reference",self.call.respond("repeat"))

    def test_negative_or_uncertain_clues_need_clarification(self):
        phrases = ("I didn't mean a star", "It never had a star", "It doesn't have any star",
                   "I don't remember a star", "I can't recall whether it had a star",
                   "I am not sure it was a star", "I don't know if it was a star")
        for previous in ("moon", "star", ""):
            for phrase in phrases:
                with self.subTest(previous=previous, phrase=phrase):
                    c = Call(self.call.desk)
                    c.respond("black backpack library " + previous)
                    c.respond(phrase)
                    self.assertNotEqual(c.facts.get("mark"), "star")
                    self.assertEqual(c.stage, "mark")
                    self.assertEqual(c.facts["place"], "library")
                    c.respond("yes")
                    self.assertFalse(c.ref)

    def test_command_with_replacement_does_not_hang_up(self):
        for command in ("Cancel that, it was a moon", "Stop, it was a moon"):
            c = Call(self.call.desk)
            c.respond("black backpack star library")
            self.assertIn("one detail", c.respond(command))
            self.assertEqual(c.stage, "mark")
            self.assertFalse(c.ref)
            c.respond("moon")
            self.assertEqual(c.stage, "review")
            c.respond("yes")
            self.assertEqual(c.desk.read(c.ref)["possible"], "A03")

    def test_no_partial_correction(self):
        self.call.respond("black backpack moon library")
        original = dict(self.call.facts)
        self.call.respond("no blue star")
        self.assertEqual(self.call.facts, original)
        self.assertEqual(self.call.disputed, {"color", "mark"})
        self.call.respond("blue")
        self.assertEqual(self.call.stage, "mark")
        self.call.respond("star")
        self.assertEqual(self.call.stage, "review")
        self.call.respond("yes")
        self.assertEqual(self.call.desk.read(self.call.ref)["possible"], "A08")

    def test_skip_and_manual_handoff_omit_disputes(self):
        for phrase in ("no star", "no star [unk]", "I didn't mean a star"):
            for action in ("skip", "staff"):
                c = Call(self.call.desk)
                c.respond("black backpack moon library")
                c.respond(phrase)
                c.respond(action)
                self.assertNotIn("mark", c.facts)
                if c.stage != "review":
                    c.respond("staff")
                self.assertNotIn("moon", c.last)
                c.respond("yes")
                case = c.desk.read(c.ref)
                self.assertIsNone(case["possible"])
                self.assertNotIn("mark", case["reported"])

    def test_interruption_explained(self):
        self.call.respond("black backpack moon library")
        self.assertIn("wait until", self.call.respond("yes", played=False))
        self.assertFalse(self.call.ref)
        self.call.respond("yes", played=True)
        self.assertTrue(self.call.ref)

    def test_post_receipt_repair_refers_to_staff(self):
        self.call.respond("black backpack star library")
        self.call.respond("yes")
        reference = self.call.ref
        case = self.call.desk.read(reference)
        reply = self.call.respond("Cancel that, it was a moon")
        self.assertIn("staff", reply.lower())
        self.assertEqual(self.call.stage, "receipt")
        self.assertEqual(self.call.ref, reference)
        self.assertEqual(self.call.desk.read(reference), case)
        self.assertNotIn("moon", reply.lower())
        self.call.respond("goodbye")
        self.assertEqual(self.call.stage, "end")

    def test_plural_contractions_and_negative_picture(self):
        phrases = ("There weren’t any stars", "There aren’t any stars",
                   "hasn’t got a star", "There was no picture of a star")
        for phrase in phrases:
            for initial in ("", "moon", "star"):
                with self.subTest(phrase=phrase, initial=initial):
                    c = Call(self.call.desk)
                    c.respond("black backpack library " + initial)
                    c.respond(phrase)
                    self.assertNotEqual(c.facts.get("mark"), "star")
                    c.respond("staff")
                    c.respond("yes")
                    reported = c.desk.read(c.ref)["reported"]
                    self.assertNotEqual(reported.get("mark"), "star")
                    self.assertEqual(reported["color"], "black")

    def test_positive_picture_and_explicit_hangups(self):
        for end in ("cancel", "stop", "hang up", "goodbye"):
            c = Call(self.call.desk)
            c.respond("black backpack library")
            c.respond("There was a picture of a star")
            self.assertEqual(c.facts["mark"], "star")
            c.respond("yes")
            self.assertTrue(c.ref)
            c.respond(end)
            self.assertEqual(c.stage, "end")

    def test_missing_possession_is_a_report(self):
        self.call.respond("I haven't seen my black backpack since the library")
        self.assertEqual(self.call.facts, {"kind":"backpack", "color":"black", "place":"library"})
        self.assertEqual(self.call.stage, "mark")

    def test_negative_picture_with_modifier(self):
        self.call.respond("black backpack moon library")
        self.call.respond("No picture of a big star")
        self.assertNotEqual(self.call.facts.get("mark"), "star")
        self.call.respond("staff")
        self.call.respond("yes")
        self.assertNotEqual(self.call.desk.read(self.call.ref)["reported"].get("mark"), "star")

class CallerControl(unittest.TestCase):
    def setUp(self):
        self.desk = Desk()
        self.addCleanup(self.desk.close)

    def report(self):
        call = Call(self.desk)
        call.respond("black backpack star library")
        self.assertEqual(call.stage, "review")
        return call

    def test_pattern_color_does_not_replace_the_item_color(self):
        call = Call(self.desk)
        call.respond("black backpack")
        self.assertEqual(call.stage, "mark")
        call.respond("a red star")
        self.assertEqual(call.facts["color"], "black")
        self.assertEqual(call.facts["mark"], "star")

    def test_contents_do_not_change_the_item_or_file_a_case(self):
        call = self.report()
        before = dict(call.facts)
        reply = call.respond("there was a laptop in it")
        self.assertEqual(call.facts, before)
        self.assertIn("backpack", reply)
        self.assertNotIn("laptop", reply)
        self.assertIsNone(call.ref)
        call.respond("actually I lost a laptop")
        self.assertEqual(call.facts, {"kind": "laptop"})

    def test_readback_after_contents_accepts_first_clear_confirmation(self):
        call = self.report()
        call.respond("there was a laptop inside")
        self.assertEqual(call.facts["kind"], "backpack")
        call.respond("yeah please")
        self.assertEqual(self.desk.read(call.ref)["possible"], "A01")

    def test_past_tense_motif(self):
        call = Call(self.desk)
        call.respond("black backpack")
        call.respond("it had a red star")
        self.assertEqual(call.facts["color"], "black")
        self.assertEqual(call.facts["mark"], "star")

    def test_multiple_edits_do_not_restore_an_invalidated_clue(self):
        call = self.report()
        call.respond("change the color, it has a moon")
        self.assertNotIn("mark", call.facts)
        call.respond("blue")
        self.assertEqual(call.stage, "mark")
        call.respond("moon")
        self.assertEqual(call.facts["mark"], "moon")

    def test_end_overrides_uncertainty_and_conflicts(self):
        for command in ("cancel", "stop", "hang up", "goodbye"):
            for clue in ("I'm not sure it was a star", "black or blue", "no blue star"):
                for phrase in (f"Please {command}, {clue}", f"{clue}, {command} please"):
                    with self.subTest(phrase=phrase):
                        call = self.report()
                        call.respond(phrase, played=False)
                        self.assertEqual(call.stage, "end")
                        call.respond("yes")
                        self.assertIsNone(call.ref)

    def test_stated_call_or_report_overrides_clues(self):
        for phrase in ("I’m not sure about a moon, please cancel my request",
                       "black or blue, stop the call", "no blue star, hang up the phone",
                       "please cancel my backpack at the bus stop"):
            call = self.report()
            call.respond(phrase)
            self.assertEqual(call.stage, "end", phrase)

    def test_negated_commands_do_not_end_call(self):
        for phrase in ("please don't hang up", "do not stop", "I don't want to cancel",
                       "Don't hang up yet", "I didn't mean to cancel", "I did not mean to stop"):
            call = self.report()
            call.respond(phrase)
            self.assertNotEqual(call.stage, "end", phrase)
            self.assertIsNone(call.ref)

    def test_no_submission_after_direct_refusal(self):
        for phrase in ("No, do not send it", "do not send it", "don't send it to the desk",
                       "No, please don't file my black backpack", "I don't want to submit it",
                       "No, I don't want you to send it", "yes wait don't send that", "Don’t save that."):
            with self.subTest(phrase=phrase):
                call = self.report()
                call.respond(phrase)
                for _ in range(2):
                    call.respond("yes")
                self.assertIsNone(call.ref)
                self.assertEqual(call.stage, "end")
        self.assertEqual(self.desk.db.execute("SELECT count(*) FROM cases").fetchone()[0], 0)

    def test_consent_withdrawal_ends_without_submission(self):
        for phrase in ("I don't consent", "I do not consent", "I withdraw my consent"):
            with self.subTest(phrase=phrase):
                call = self.report()
                reply = call.respond(phrase)
                self.assertIn("goodbye", reply.lower())
                self.assertEqual(call.stage, "end")
                self.assertIsNone(call.ref)
                call.respond("yes")
                self.assertIsNone(call.ref)

        # A correction that starts with the same discourse cue is still a
        # clue, not a withdrawal of consent.
        call = self.report()
        call.respond("I changed my mind, it's blue")
        self.assertNotEqual(call.stage, "end")
        self.assertEqual(call.facts["color"], "blue")
        self.assertIsNone(call.ref)

    def test_repair_and_transit_stops_stay_open(self):
        for phrase in ("stop, I mean blue", "cancel that, actually blue",
                       "Stop, sorry, I meant blue", "Stop, no, I mean blue"):
            call = self.report()
            call.respond(phrase)
            self.assertEqual(call.stage, "color")
            call.respond("blue")
            call.respond("yes")
            self.assertEqual(self.desk.read(call.ref)["reported"]["color"], "blue")
        for place in ("bus", "train"):
            call = self.report()
            call.respond(f"I left it at the {place} stop")
            self.assertEqual(call.facts["place"], place)
            self.assertEqual(call.stage, "review")

    def test_stop_as_location(self):
        for phrase in ("I left it at my stop", "at the library stop", "near our stop"):
            call = self.report()
            call.respond(phrase)
            self.assertNotEqual(call.stage, "end", phrase)
            self.assertIsNone(call.ref)

    def test_bare_cancel_explains_existing_report_before_hangup(self):
        for phrase in ("Cancel", "Please cancel.", "Actually, cancel"):
            with self.subTest(phrase=phrase):
                call = self.report()
                call.respond("yes")
                reference = call.ref
                original = self.desk.read(reference)
                reply = call.respond(phrase).lower()
                self.assertIn("staff", reply)
                self.assertIn("cancel", reply)
                self.assertIn("goodbye", reply)
                self.assertEqual(call.stage, "end")
                self.assertEqual(call.ref, reference)
                self.assertEqual(self.desk.read(reference), original)

    def test_retracted_cancellation_preserves_review(self):
        for phrase in ("Cancel, no wait, actually don't cancel",
                       "Stop, actually I don't want to hang up"):
            with self.subTest(phrase=phrase):
                call = self.report()
                original = call.facts.copy()
                call.respond(phrase)
                self.assertEqual(call.stage, "review")
                self.assertEqual(call.facts, original)
                self.assertEqual(call.last, call.summary)
                self.assertIsNone(call.ref)
                call.respond("yes please")
                self.assertEqual(self.desk.read(call.ref)["reported"], original)

    def test_repair_cue_with_field_context_keeps_call_open(self):
        for phrase in ("Stop, I meant the location",
                       "Stop, actually don't change the color"):
            with self.subTest(phrase=phrase):
                call = self.report()
                original = call.facts.copy()
                call.respond(phrase)
                self.assertEqual(call.stage, "review")
                self.assertEqual(call.facts, original)
                self.assertEqual(call.last, call.summary)
                self.assertIsNone(call.ref)
                call.respond("actually at the cafe")
                self.assertEqual(call.facts["place"], "cafe")
                self.assertIsNone(call.ref)

    def test_cancellation_without_replacement_is_final(self):
        for phrase in ("Cancel that, actually", "Please cancel that, actually.",
                       "Cancel, I mean", "Stop, actually"):
            with self.subTest(phrase=phrase):
                call = self.report()
                call.respond(phrase)
                self.assertEqual(call.stage, "end")
                call.respond("yes please")
                self.assertIsNone(call.ref)
        self.assertEqual(self.desk.db.execute("SELECT COUNT(*) FROM cases").fetchone()[0], 0)

    def test_item_as_context_preserves_other_clues(self):
        call = self.report()
        call.respond("change the color of the item to blue")
        self.assertEqual(call.stage, "review")
        self.assertEqual(call.facts, {"kind": "backpack", "color": "blue",
                                      "mark": "star", "place": "library"})
        self.assertIsNone(call.ref)
        call.respond("yes please")
        self.assertEqual(self.desk.read(call.ref)["possible"], "A08")

    def test_edit_context_and_explicit_targets_are_distinct(self):
        for phrase, targets in (
            ("change the color of my item", {"color"}),
            ("change the pattern on the item", {"mark"}),
            ("change the color and pattern of the item", {"color", "mark"}),
            ("change the color and the item", {"color", "kind"}),
            ("cancel that, actually change the pattern", {"mark"}),
        ):
            with self.subTest(phrase=phrase):
                call = self.report()
                call.respond(phrase)
                self.assertEqual(call.disputed, targets)
                if "kind" in targets:
                    self.assertEqual(call.facts, {})
                else:
                    self.assertEqual(call.facts["kind"], "backpack")
                    self.assertEqual(call.facts["place"], "library")
                self.assertIsNone(call.ref)

    def test_named_request_after_receipt_requires_staff(self):
        for phrase in ("Cancel my request", "please cancel the report"):
            call = self.report()
            call.respond("yes")
            reference = call.ref
            original = self.desk.read(reference)
            reply = call.respond(phrase).lower()
            self.assertIn("staff", reply)
            self.assertIn("cancel", reply)
            self.assertEqual(call.stage, "receipt")
            self.assertEqual(call.ref, reference)
            self.assertEqual(self.desk.read(reference), original)
            call.respond("cancel")
            self.assertEqual(call.stage, "end")

    def test_unknown_cancel_target_after_receipt_requires_staff(self):
        call = self.report()
        call.respond("yes")
        reference = call.ref
        original = self.desk.read(reference)
        reply = call.respond("cancel my repeat work")
        self.assertIn("staff", reply.lower())
        self.assertEqual(call.stage, "receipt")
        self.assertEqual(call.ref, reference)
        self.assertEqual(self.desk.read(reference), original)

    def test_explicit_end_after_receipt_preserves_original(self):
        call = self.report()
        call.respond("yes")
        original = self.desk.read(call.ref)
        self.assertIn("staff", call.respond("do not send it").lower())
        call.respond("I can't remember a star, please hang up")
        self.assertEqual(call.stage, "end")
        self.assertEqual(self.desk.read(call.ref), original)


class Sink:
    async def send_json(self, data):
        pass


class Readback(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.desk = Desk()
        self.addCleanup(self.desk.close)
        self.reply = "yes please"

        async def local(method, *args):
            return SILENCE if method == "say" else self.reply

        self.stream = Stream(Sink(), self.desk, local)
        self.stream.sid = "synthetic"
        await self.stream.respond("black backpack moon library")
        await self.stream.playback
        self.assertEqual(self.stream.call.stage, "review")

    async def mark(self):
        await self.stream.handle(dict(event="mark", streamSid="synthetic",
                                      mark={"name": self.stream.mark}))

    async def feed(self, data):
        await self.stream.handle(dict(event="media", streamSid="synthetic",
            media={"track":"inbound", "payload":base64.b64encode(data).decode()}))
        await self.stream.playback

    def count(self):
        return self.desk.db.execute("SELECT COUNT(*) FROM cases").fetchone()[0]

    async def early(self, size):
        audio = bytes(FRAME*5) + SILENCE * 30
        await self.feed(audio[:size])
        await self.mark()
        await self.feed(audio[size:])
        self.assertEqual(self.count(), 0)
        self.assertIn("wait until", self.stream.call.last)
        await self.mark()
        await self.feed(audio)
        self.assertEqual(self.count(), 1)
        self.assertEqual(self.desk.read(self.stream.call.ref)["possible"], "A03")

    async def test_first_frame(self):
        await self.early(FRAME)

    async def test_second_frame(self):
        await self.early(2*FRAME)

    async def test_partial_frame(self):
        await self.early(FRAME//2)

    async def test_correction_still_works(self):
        self.reply = "actually a star"
        await self.feed(bytes(FRAME))
        await self.mark()
        await self.feed(bytes(FRAME*5) + SILENCE*30)
        self.assertEqual(self.count(), 0)
        self.assertEqual(self.stream.call.facts["mark"], "star")

    async def test_quiet_before_mark_allows_prompt_reply(self):
        await self.feed(SILENCE*10)
        await self.mark()
        await self.feed(bytes(FRAME*5) + SILENCE*30)
        self.assertEqual(self.count(), 1)

    async def test_old_noise_does_not_block_later_consent(self):
        await self.feed(bytes(FRAME))
        await self.mark()
        await self.feed(SILENCE*12 + bytes(FRAME*5) + SILENCE*30)
        self.assertEqual(self.count(), 1)
