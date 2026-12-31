# Cluebell

Six black backpacks are waiting at lost and found. Which question would help a caller identify theirs without reading the inventory aloud?

Cluebell asks for a clue, lets the caller correct it and reads the description back. It saves a request for staff only after the full read-back and an explicit affirmative such as “yes” or “yes please”. A bare “correct” prompts another read-back because speech recognition can confuse “incorrect” with “correct”. A six-digit reference locates that request. Staff still need to verify ownership in person.

**Twilio Voice AI Hackathon · Track 1 · Local prototype.** The browser demo and signed Media Streams replay use fictional inventory. The replay runs real speech recognition and synthesis against a simulated Twilio peer on loopback. Live Twilio calls and carrier performance remain unverified.

## Run locally

Use Linux x86-64, CPython 3.12, uv, Bash, curl and sha256sum. This project uses Python 3.12's `audioop`. Setup needs internet access for the pinned packages and about 100 MB of speech model downloads. The script checks model files against SHA-256 digests. No Twilio credentials or microphone are needed for the sample.

```bash
./setup.sh
./run demo
```

Open [the local console](http://127.0.0.1:8765) on the same machine. Select **Play sample call** and keep the tab active. Watch the receipt change from a star to a moon. Listen for the corrected description before the caller confirms it. The browser uses an in-memory desk. Stop with Ctrl+C.

Select **Try it yourself** to type or turn on the microphone. Use headphones and fictional details. Follow the [walkthrough](DEMO.md) or try these short turns in a fresh session.

| You say | What to watch for |
| --- | --- |
| I lost a black backpack. | Cluebell asks about the pattern. |
| It has a star. | It asks where you last had it. |
| Actually, a moon. At the library. | The receipt changes and Cluebell reads back the correction. |
| I want to change the pattern. | Cluebell reopens only that clue, highlights it in the console and waits for a fresh answer. |
| A heart. | Cluebell reads back a black backpack with a heart at the library. |
| Yes, that is correct. | Wait until the full read-back ends before confirming. A desk reference appears. |
| Repeat the number. | You hear the same reference again. |
| Goodbye. | The session ends. |

Try a blue backpack next. Cluebell asks about location first because all three blue bags share the same pattern. “Skip”, “help”, “repeat”, “start over”, “staff” and “cancel” are available. “Staff” requests manual review without connecting a live operator.

If a read-back contains one wrong clue, say “I want to change the color”, “I want to change the location” or “the pattern is wrong”. The console clears and highlights that field; nothing is sent until the replacement is read back and confirmed. For example, say “I want to change the pattern”, then answer “a moon”. “Change the color of the item to blue” updates only the color in one turn.

Before confirmation, “cancel”, “I don't consent” and “I withdraw my consent” end the call without creating a desk record. “Cancel that, actually” also ends the call unless the caller adds a correction such as “blue”. After confirmation, saying “cancel” ends the call with a reminder that the report is still at the desk. Ask staff to cancel a filed report.

## Verify the Twilio integration locally

After setup, run these commands in the project directory.

```bash
./run test
./run replay
```

The test suite covers 72 complete or partial inventory descriptions, competing clues, negation, interrupted confirmations, isolated sessions, expiry and rejection of invalid signatures and audio formats.

The replay signs a webhook and WebSocket upgrade with a fixture key. It checks the returned TwiML and sends the synthetic caller's audio in 20 ms frames. The client interrupts the greeting and acknowledges the cleared audio. The assistant receives audio alone, without a caller transcript. The replay checks the playback marks, reference repeat duration and clean shutdown. Expect one pending report with a possible staff-side match of `A03`.

- `artifacts/replay.json` contains the recognized turns, marks, frame count, local timing and staff result.
- `artifacts/loopback.wav` assembles the caller and assistant audio for listening. The client sends frames in bursts. The recording omits processing delays and cannot measure phone latency.

## How the assistant decides

1. [The transport](server.py) uses the Twilio Python SDK to validate signatures and generate `<Connect><Stream>` TwiML. It accepts inbound mono G.711 μ-law at 8 kHz. Speech onset interrupts playback and sends a `clear`. A stale `mark` cannot complete the read-back. Detecting speech takes three consecutive loud frames. If a playback acknowledgement arrives during those frames, Cluebell still processes a correction. For an early “yes”, it repeats the summary and asks again. The same guard covers a loud frame split across the acknowledgement and recent loud audio in the 160 ms lookback. Brief noise can trigger an extra read-back.
2. [The speech worker](speech.py) converts audio to 16 kHz PCM for Vosk's bounded English vocabulary. Recognition runs at the end of a turn after 540 ms of quiet or 12 seconds of speech. Piper synthesizes both voices locally at different speaking rates.
3. [The dialogue engine](desk.py) trains a small naive Bayes intent classifier on synthetic examples at startup. Explicit commands and evidence take precedence. A parser handles contradictions, corrections and uncertainty. No remote language model runs during a call.
4. For 18 fictional inventory rows, Cluebell chooses the unanswered question with the highest Shannon entropy among compatible items. Only the question goes to the caller. The question order can reveal indirect information about the inventory, so use synthetic data only.
5. A staff suggestion requires one compatible item, at least four consistent details including kind and pattern, and no unresolved blocks. Otherwise the desk receives the reported details without an item suggestion. Cluebell cannot release an item or place outbound calls.

## Operational limits

The unsigned browser demo is for loopback only. **Never expose demo mode through a proxy.** The separate signed mode serves only the voice webhook and media stream. Its signature checks still need verification against a real Twilio handshake. Signed mode stores canonical fields, a possible item identifier, reference and expiry in local SQLite. Records expire after 24 hours and are pruned on the next save or lookup. Synthetic replay intentionally writes its own local test files.

This single-worker prototype limits sessions to five minutes. Short English descriptions work best. Accents, background noise, unknown words and complex edits can lead to errors. In synthetic tests the recognizer sometimes heard “Yes, that isn’t correct” as “yes that is correct” and “Guess please” as “yes please”. Adding these phrases to the vocabulary prevented those filings in our test clips. The recognizer can still mistake other words for consent. A playback acknowledgement records the order of messages at the server. It cannot establish exactly what someone heard on a handset. Use fictional details only. Synthetic tests cannot establish accuracy on human speech. A real service would need privacy and security review, staff authentication, access controls, retention enforcement and testing on actual phone lines.

## Authorship and license

OpenAI Codex agents authored and tested the implementation. Claude reviewed the code. DeepSeek suggested synthetic test phrases. The speech engines and models used by the application are listed in [Third-party components](THIRD_PARTY.md).

SPDX-License-Identifier: GPL-3.0-or-later

Cluebell is free software. You may redistribute it and modify it under the GNU General Public License as published by the Free Software Foundation, either version 3 or, at your option, any later version. It comes without any warranty, including implied warranties of merchantability or fitness for a particular purpose. See the [full license](LICENSE).
